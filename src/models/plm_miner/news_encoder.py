"""News encoders for PLM-MINER.

* ``PLMNewsEncoder`` — end-to-end fine-tuned pretrained language model (default:
  ``roberta-base``) over ``"[CAT] category / subcategory [TITLE] title [ABS] abstract"``.
  Unfreezes the top ``trainable_layers`` Transformer blocks (or all layers when ``<= 0``
  is not used and ``trainable_layers == -1``), pools token states with additive attention,
  and projects to ``dim``.
* ``FeatureNewsEncoder`` — lightweight CPU encoder over precomputed TF-IDF SVD features
  and category embeddings, used for unit tests and local CPU smoke runs.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn


def amp_dtype(device: torch.device) -> torch.dtype:
    """Use native bf16 on Ampere+ GPUs (sm_80+: RTX 30/40xx, A100, H100, L4), fp16 otherwise."""
    if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8:
        return torch.bfloat16
    return torch.float16


class AdditiveAttentionPooling(nn.Module):
    """Attention pooling: softmax(q^T tanh(W h_t)) weighted sum over valid tokens."""

    def __init__(self, input_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.proj = nn.Linear(input_dim, hidden_dim)
        self.query = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, states: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        logits = self.query(torch.tanh(self.proj(states))).squeeze(-1)
        if mask is not None:
            logits = logits.masked_fill(~mask.bool(), torch.finfo(logits.dtype).min)
        weights = torch.softmax(logits, dim=-1)
        if mask is not None:
            weights = weights * mask.to(weights.dtype)
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return torch.einsum("...t,...td->...d", weights, states)


class FeatureNewsEncoder(nn.Module):
    """Lightweight CPU news encoder over fixed dense features (for tests / CPU smoke checks)."""

    def __init__(
        self,
        dense_features: np.ndarray,
        category_ids: np.ndarray,
        subcategory_ids: np.ndarray,
        dim: int = 256,
        category_dim: int = 32,
        dropout: float = 0.1,
    ):
        super().__init__()
        features = torch.as_tensor(np.asarray(dense_features, dtype=np.float32))
        self.register_buffer("dense", features, persistent=True)
        self.register_buffer("category", torch.as_tensor(np.asarray(category_ids, np.int64)))
        self.register_buffer("subcategory", torch.as_tensor(np.asarray(subcategory_ids, np.int64)))
        self.category_embedding = nn.Embedding(int(self.category.max()) + 2, category_dim)
        self.subcategory_embedding = nn.Embedding(int(self.subcategory.max()) + 2, category_dim)
        self.mlp = nn.Sequential(
            nn.Linear(features.shape[1] + 2 * category_dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.norm = nn.LayerNorm(dim)
        self.dim = dim
        self.num_items = features.shape[0]

    def forward(self, item_ids: torch.Tensor) -> torch.Tensor:
        ids = item_ids.clamp(0, self.num_items - 1)
        x = torch.cat(
            [
                self.dense[ids],
                self.category_embedding(self.category[ids] + 1),
                self.subcategory_embedding(self.subcategory[ids] + 1),
            ],
            dim=-1,
        )
        return self.norm(self.mlp(x))

    @torch.no_grad()
    def encode_all(self, batch_size: int = 8192) -> torch.Tensor:
        outputs = []
        for start in range(0, self.num_items, batch_size):
            ids = torch.arange(
                start, min(start + batch_size, self.num_items), device=self.dense.device
            )
            outputs.append(self(ids))
        return torch.cat(outputs)


class PLMNewsEncoder(nn.Module):
    """End-to-end fine-tuned PLM over pre-tokenized news (with in-batch deduplication)."""

    def __init__(
        self,
        token_ids: np.ndarray,
        attention_mask: np.ndarray,
        model_name: str = "roberta-base",
        dim: int = 256,
        trainable_layers: int = 4,
        gradient_checkpointing: bool = False,
        dropout: float = 0.1,
        backbone: nn.Module | None = None,
    ):
        super().__init__()
        if backbone is not None:
            self.backbone = backbone.float()
        else:
            from transformers import AutoModel

            # Keep float32 master weights for AMP (some Hub checkpoints store fp16).
            self.backbone = AutoModel.from_pretrained(model_name).float()
        self._configure_trainable_layers(trainable_layers)
        if gradient_checkpointing and hasattr(self.backbone, "gradient_checkpointing_enable"):
            self._enable_checkpointing()
        hidden = int(self.backbone.config.hidden_size)
        self.pool = AdditiveAttentionPooling(hidden, 256)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, dim))
        self.norm = nn.LayerNorm(dim)
        self.register_buffer("token_ids", torch.as_tensor(np.asarray(token_ids, np.int64)))
        self.register_buffer("attention", torch.as_tensor(np.asarray(attention_mask, np.int64)))
        self.dim = dim
        self.num_items = self.token_ids.shape[0]

    def _configure_trainable_layers(self, trainable_layers: int) -> None:
        if trainable_layers < 0:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = True
            return
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        if trainable_layers == 0:
            return
        encoder: Any = getattr(self.backbone, "encoder", None)
        layers = list(getattr(encoder, "layer", [])) if encoder is not None else []
        for layer in layers[max(0, len(layers) - trainable_layers) :]:
            for parameter in layer.parameters():
                parameter.requires_grad = True
        for name in ("rel_embeddings", "LayerNorm"):
            module = getattr(encoder, name, None) if encoder is not None else None
            if module is not None:
                for parameter in module.parameters():
                    parameter.requires_grad = True

    def _enable_checkpointing(self) -> None:
        # Non-reentrant checkpointing guarantees trainable upper layers receive gradients
        # even when lower layers are frozen.
        try:
            self.backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            self.backbone.gradient_checkpointing_enable()
            if hasattr(self.backbone, "enable_input_require_grads"):
                self.backbone.enable_input_require_grads()

    def forward(self, item_ids: torch.Tensor) -> torch.Tensor:
        """Encode each unique news item in the batch once, then scatter back."""
        flat = item_ids.reshape(-1).clamp(0, self.num_items - 1)
        unique, inverse = torch.unique(flat, return_inverse=True)
        tokens = self.token_ids[unique]
        mask = self.attention[unique]
        width = max(1, int(mask.sum(dim=1).max().item()))
        tokens, mask = tokens[:, :width], mask[:, :width]
        states = self.backbone(input_ids=tokens, attention_mask=mask).last_hidden_state
        pooled = self.pool(states, mask)
        encoded = self.norm(self.head(pooled))
        return encoded[inverse].reshape(*item_ids.shape, self.dim)

    @torch.no_grad()
    def encode_all(self, batch_size: int = 1024) -> torch.Tensor:
        """Encode the entire catalog once (eval mode, length-sorted batches) into a dense table."""
        was_training = self.training
        self.eval()
        try:
            device = self.token_ids.device
            use_amp = device.type == "cuda"
            outputs = []
            order = torch.argsort(self.attention.sum(dim=1), descending=True)
            for start in range(0, self.num_items, batch_size):
                ids = order[start : start + batch_size]
                with torch.autocast(device.type, dtype=amp_dtype(device), enabled=use_amp):
                    outputs.append(self(ids).float())
            table = torch.empty(self.num_items, self.dim, device=device)
            table[order] = torch.cat(outputs)
            return table
        finally:
            self.train(was_training)


def build_news_text(category: str, subcategory: str, title: str, abstract: str) -> str:
    """Multi-field news text input; omits [ABS] when abstract is missing."""
    parts = [f"[CAT] {category or ''} / {subcategory or ''}", f"[TITLE] {title or ''}"]
    if abstract:
        parts.append(f"[ABS] {abstract}")
    return " ".join(parts)
