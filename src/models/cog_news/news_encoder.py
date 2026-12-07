"""News encoders for CoG-News.

* ``PLMNewsEncoder`` — end-to-end fine-tuned pretrained LM (DeBERTa-v3 / RoBERTa) over
  ``"[CAT] category / subcategory [TITLE] title [ABS] abstract"``; only the top
  ``trainable_layers`` blocks are unfrozen, token states are pooled by additive attention
  and projected to ``dim``. Needs ``transformers`` (GPU notebook).
* ``FeatureNewsEncoder`` — CPU-friendly encoder over precomputed dense text features
  (TF-IDF SVD + Wikidata entity mean) plus learned category / subcategory embeddings.
  Used for local smoke runs and as the "frozen features" ablation.

Both map ``item_idx`` tensors to ``[*, dim]`` embeddings and support ``encode_all`` to
export the full news table used for offline evaluation and CPU serving.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn


def amp_dtype(device: torch.device) -> torch.dtype:
    """bf16 only on GPUs with native support (Ampere+, sm_80). ``is_bf16_supported()``
    also reports *emulated* bf16 on T4/V100, which is several times slower than fp16."""
    if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8:
        return torch.bfloat16
    return torch.float16


class AdditiveAttentionPooling(nn.Module):
    """softmax(q^T tanh(W h_t)) weighted sum over valid positions."""

    def __init__(self, input_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.proj = nn.Linear(input_dim, hidden_dim)
        self.query = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, states: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        logits = self.query(torch.tanh(self.proj(states))).squeeze(-1)
        if mask is not None:
            logits = logits.masked_fill(~mask.bool(), torch.finfo(logits.dtype).min)
        weights = torch.softmax(logits, dim=-1)
        if mask is not None:  # rows with no valid token -> zero vector, never NaN
            weights = weights * mask.float()
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return torch.einsum("...t,...td->...d", weights, states)


class FeatureNewsEncoder(nn.Module):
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
    """Fine-tuned PLM over pre-tokenized news (``token_ids``/``attention_mask`` buffers)."""

    def __init__(
        self,
        token_ids: np.ndarray,
        attention_mask: np.ndarray,
        model_name: str = "microsoft/deberta-v3-base",
        dim: int = 256,
        trainable_layers: int = 4,
        gradient_checkpointing: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        from transformers import AutoModel  # optional dependency (GPU notebook)

        # Hub checkpoints may be stored in fp16 (deberta-v3-base is) and transformers v5 keeps
        # the stored dtype: AMP needs float32 master weights (GradScaler refuses fp16 grads).
        self.backbone = AutoModel.from_pretrained(model_name).float()
        self._freeze_lower_layers(trainable_layers)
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

    def _freeze_lower_layers(self, trainable_layers: int) -> None:
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        encoder: Any = getattr(self.backbone, "encoder", None)
        layers = list(getattr(encoder, "layer", [])) if encoder is not None else []
        for layer in layers[len(layers) - trainable_layers :] if trainable_layers > 0 else []:
            for parameter in layer.parameters():
                parameter.requires_grad = True
        # DeBERTa keeps relative-position embeddings / final norm on the encoder itself.
        for name in ("rel_embeddings", "LayerNorm"):
            module = getattr(encoder, name, None) if encoder is not None else None
            if module is not None and trainable_layers > 0:
                for parameter in module.parameters():
                    parameter.requires_grad = True

    def _enable_checkpointing(self) -> None:
        # Non-reentrant checkpointing: with the reentrant default (transformers < 5) the
        # first trainable layer receives inputs from frozen layers that do not require
        # grad, so the checkpointed trainable layers silently get *no* gradient
        # (reproduced with RoBERTa; DeBERTa only escapes via its trainable rel_embeddings).
        try:
            self.backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:  # very old transformers: make the embedding output require grad
            self.backbone.gradient_checkpointing_enable()
            if hasattr(self.backbone, "enable_input_require_grads"):
                self.backbone.enable_input_require_grads()

    def forward(self, item_ids: torch.Tensor) -> torch.Tensor:
        """Encode only the *unique* news in the batch (in-batch dedup), then scatter back."""
        flat = item_ids.reshape(-1).clamp(0, self.num_items - 1)
        unique, inverse = torch.unique(flat, return_inverse=True)
        tokens = self.token_ids[unique]
        mask = self.attention[unique]
        # Tokens are right-padded to max_tokens: drop all-padding columns of this batch.
        width = max(1, int(mask.sum(dim=1).max().item()))
        tokens, mask = tokens[:, :width], mask[:, :width]
        states = self.backbone(input_ids=tokens, attention_mask=mask).last_hidden_state
        pooled = self.pool(states, mask)
        encoded = self.norm(self.head(pooled))
        return encoded[inverse].reshape(*item_ids.shape, self.dim)

    @torch.no_grad()
    def encode_all(self, batch_size: int = 512) -> torch.Tensor:
        device = self.token_ids.device
        use_amp = device.type == "cuda"
        outputs = []
        # Length-sorted batches waste far less compute on padding; restore order at the end.
        order = torch.argsort(self.attention.sum(dim=1), descending=True)
        for start in range(0, self.num_items, batch_size):
            ids = order[start : start + batch_size]
            with torch.autocast(device.type, dtype=amp_dtype(device), enabled=use_amp):
                outputs.append(self(ids).float())
        table = torch.empty(self.num_items, self.dim, device=device)
        table[order] = torch.cat(outputs)
        return table


def build_news_text(category: str, subcategory: str, title: str, abstract: str) -> str:
    """Multi-field PLM input; missing abstracts (≈5%) simply drop the [ABS] segment."""
    parts = [f"[CAT] {category or ''} / {subcategory or ''}", f"[TITLE] {title or ''}"]
    if abstract:
        parts.append(f"[ABS] {abstract}")
    return " ".join(parts)
