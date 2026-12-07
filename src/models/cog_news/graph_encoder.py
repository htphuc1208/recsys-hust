"""Heterogeneous News–Entity–CoClick graph encoder (relational GAT, pure PyTorch).

Nodes: every news item (``num_items``) followed by every Wikidata entity (``num_entities``)
in one index space. Relations (directed, message flows ``src -> dst``):

* ``news->entity`` / ``entity->news`` — entity membership from title + abstract entities
  (public metadata of train/dev/test news; no labels),
* ``news->news`` — global co-click edges mined from *train-only* click histories, top-K
  neighbours per item by PMI (no Dev/Test interaction ever enters the graph).

Two RGAT layers let a brand-new article (co-click degree 0) receive collaborative signal
through its entities: warm news → entity (layer 1) → cold news (layer 2). The output is
fused with the text embedding by a gated residual::

    e_final = LayerNorm(e_text + sigmoid(W_g [e_text || h_gnn]) * h_gnn)

so the gate can fall back to ``e_text`` for isolated articles (no entity, no clicks).
Implemented with ``index_add_`` / ``scatter_reduce`` so no ``torch-geometric`` is needed.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RELATIONS = ("news_to_entity", "entity_to_news", "news_to_news")


@dataclass
class NewsEntityGraph:
    num_items: int
    num_entities: int
    edges: dict[str, torch.Tensor]  # relation -> LongTensor [2, E] (src, dst) global ids
    edge_weight: dict[str, torch.Tensor]

    @property
    def num_nodes(self) -> int:
        return self.num_items + self.num_entities

    def to(self, device: torch.device | str) -> NewsEntityGraph:
        return NewsEntityGraph(
            self.num_items,
            self.num_entities,
            {name: edge.to(device) for name, edge in self.edges.items()},
            {name: weight.to(device) for name, weight in self.edge_weight.items()},
        )

    def degree(self, relation: str) -> np.ndarray:
        dst = self.edges[relation][1].cpu().numpy()
        return np.bincount(dst, minlength=self.num_nodes)[: self.num_items]


def _reduce_pairs(codes: np.ndarray, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    unique, inverse = np.unique(codes, return_inverse=True)
    return unique, np.bincount(inverse, weights=counts).astype(np.int64)


def mine_coclick_edges(
    histories: Iterable[list[int] | np.ndarray],
    num_items: int,
    top_k: int = 10,
    window: int = 20,
    min_count: int = 2,
    chunk_pairs: int = 5_000_000,
) -> tuple[np.ndarray, np.ndarray]:
    """PMI-ranked co-click neighbours from click sequences (pass *train* histories only).

    Vectorized: unordered pairs inside the last ``window`` distinct clicks of each sequence
    are encoded as ``lo * num_items + hi`` and counted chunk-wise with ``np.unique``, so the
    full MIND train set (~650K users) fits in a few GB. Returns ``[2, E]`` (src, dst) edges
    keeping the ``top_k`` highest-PMI neighbours of every destination, plus PMI weights.

    PMI is sequence-level: ``log(c(i, j) · U / (c(i) · c(j)))`` with ``c`` counting the
    sequences that contain the item(s) and ``U`` the number of sequences, so PMI > 0 means
    "co-clicked more often than chance" and the ``max(PMI, 0)`` edge weight is meaningful.
    """
    item_counts = np.zeros(num_items, dtype=np.int64)
    num_sequences = 0
    pending: list[np.ndarray] = []
    pending_size = 0
    reduced_codes = np.zeros(0, dtype=np.int64)
    reduced_counts = np.zeros(0, dtype=np.int64)

    def flush() -> None:
        nonlocal pending, pending_size, reduced_codes, reduced_counts
        if not pending:
            return
        codes = np.concatenate([reduced_codes, *pending])
        counts = np.concatenate([reduced_counts, np.ones(pending_size, dtype=np.int64)])
        reduced_codes, reduced_counts = _reduce_pairs(codes, counts)
        pending, pending_size = [], 0

    for history in histories:
        items = np.asarray(history, dtype=np.int64).reshape(-1)
        items = items[(items >= 0) & (items < num_items)][-window:]
        items = items[np.sort(np.unique(items, return_index=True)[1])]
        if items.size == 0:
            continue
        item_counts[items] += 1
        num_sequences += 1
        if items.size < 2:
            continue
        a, b = np.triu_indices(items.size, 1)
        lo = np.minimum(items[a], items[b])
        hi = np.maximum(items[a], items[b])
        pending.append(lo * num_items + hi)
        pending_size += lo.size
        if pending_size >= chunk_pairs:
            flush()
    flush()

    keep = reduced_counts >= min_count
    codes, counts = reduced_codes[keep], reduced_counts[keep]
    if codes.size == 0:
        return np.zeros((2, 0), dtype=np.int64), np.zeros(0, dtype=np.float32)
    lo, hi = codes // num_items, codes % num_items
    pmi = np.log(
        counts * float(num_sequences) / (item_counts[lo] * item_counts[hi]).astype(np.float64)
    )
    src = np.concatenate([hi, lo])
    dst = np.concatenate([lo, hi])
    weight = np.concatenate([pmi, pmi])
    order = np.lexsort((-weight, dst))  # by destination, best PMI first
    src, dst, weight = src[order], dst[order], weight[order]
    starts = np.r_[0, np.flatnonzero(np.diff(dst)) + 1]
    rank = np.arange(dst.size) - np.repeat(starts, np.diff(np.r_[starts, dst.size]))
    keep_top = rank < top_k
    edges = np.stack([src[keep_top], dst[keep_top]]).astype(np.int64)
    return edges, np.maximum(weight[keep_top], 0.0).astype(np.float32)


def build_graph(
    num_items: int,
    item_entities: list[list[int]],
    num_entities: int,
    coclick_edges: np.ndarray | None = None,
    coclick_weight: np.ndarray | None = None,
) -> NewsEntityGraph:
    """``item_entities[i]`` = local entity ids (0..num_entities-1) of news ``i``."""
    news, entity = [], []
    for item, entities in enumerate(item_entities[:num_items]):
        for local in {int(e) for e in entities if 0 <= int(e) < num_entities}:
            news.append(item)
            entity.append(num_items + local)
    membership = torch.as_tensor(np.asarray([news, entity], dtype=np.int64).reshape(2, -1))
    edges = {
        "news_to_entity": membership,
        "entity_to_news": membership.flip(0),
    }
    weights = {
        "news_to_entity": torch.ones(membership.shape[1]),
        "entity_to_news": torch.ones(membership.shape[1]),
    }
    if coclick_edges is not None and coclick_edges.size:
        edges["news_to_news"] = torch.as_tensor(coclick_edges, dtype=torch.long)
        weights["news_to_news"] = torch.as_tensor(
            coclick_weight if coclick_weight is not None else np.ones(coclick_edges.shape[1]),
            dtype=torch.float32,
        )
    else:
        edges["news_to_news"] = torch.zeros((2, 0), dtype=torch.long)
        weights["news_to_news"] = torch.zeros(0)
    return NewsEntityGraph(num_items, num_entities, edges, weights)


def _segment_softmax(scores: torch.Tensor, index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Softmax of edge scores grouped by destination node (numerically stable)."""
    maximum = torch.full((num_nodes,) + scores.shape[1:], float("-inf"), device=scores.device)
    maximum = maximum.scatter_reduce(
        0, index.view(-1, *([1] * (scores.dim() - 1))).expand_as(scores), scores, reduce="amax"
    )
    exp = torch.exp(scores - maximum[index])
    denom = torch.zeros((num_nodes,) + scores.shape[1:], device=scores.device)
    denom.index_add_(0, index, exp)
    return exp / denom[index].clamp_min(1e-16)


class RelationalGATLayer(nn.Module):
    """Per-relation GATv2-style attention; messages summed over relations + self loop."""

    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.1, relations=RELATIONS):
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.dim, self.heads, self.head_dim = dim, heads, dim // heads
        self.relations = tuple(relations)
        self.src_proj = nn.ModuleDict({r: nn.Linear(dim, dim, bias=False) for r in self.relations})
        self.dst_proj = nn.ModuleDict({r: nn.Linear(dim, dim, bias=False) for r in self.relations})
        self.attn = nn.ParameterDict(
            {r: nn.Parameter(torch.randn(heads, self.head_dim) * 0.1) for r in self.relations}
        )
        self.self_loop = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, graph: NewsEntityGraph) -> torch.Tensor:
        num_nodes = x.shape[0]
        out = self.self_loop(x)
        for relation in self.relations:
            edge = graph.edges.get(relation)
            if edge is None or edge.numel() == 0:
                continue
            src, dst = edge[0], edge[1]
            h_src = self.src_proj[relation](x)[src].view(-1, self.heads, self.head_dim)
            h_dst = self.dst_proj[relation](x)[dst].view(-1, self.heads, self.head_dim)
            score = (F.leaky_relu(h_src + h_dst, 0.2) * self.attn[relation]).sum(-1)
            weight = graph.edge_weight.get(relation)
            if weight is not None and weight.numel():
                score = score + torch.log1p(weight).unsqueeze(-1)
            alpha = self.dropout(_segment_softmax(score, dst, num_nodes))
            message = (h_src * alpha.unsqueeze(-1)).reshape(-1, self.dim)
            out = out.index_add(0, dst, message)
        return self.norm(x + self.dropout(F.gelu(out)))


class NewsEntityGraphEncoder(nn.Module):
    """Two RGAT layers over news+entity nodes and a gated residual fusion with text."""

    def __init__(
        self,
        dim: int,
        num_entities: int,
        entity_init: np.ndarray | None = None,
        layers: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.entity_embedding = nn.Embedding(max(1, num_entities), dim)
        if entity_init is not None and num_entities:
            init = torch.as_tensor(np.asarray(entity_init, dtype=np.float32))
            self.entity_proj = nn.Linear(init.shape[1], dim)
            self.register_buffer("entity_init", init)
        else:
            self.entity_proj = None
            self.entity_init = None
        self.layers = nn.ModuleList(
            [RelationalGATLayer(dim, heads, dropout) for _ in range(layers)]
        )
        self.gate = nn.Linear(2 * dim, dim)
        self.out_norm = nn.LayerNorm(dim)

    def entity_states(self) -> torch.Tensor:
        states = self.entity_embedding.weight
        if self.entity_proj is not None and self.entity_init is not None:
            states = states + self.entity_proj(self.entity_init)
        return states

    def forward(self, text_embeddings: torch.Tensor, graph: NewsEntityGraph) -> torch.Tensor:
        """``text_embeddings``: [num_items, dim] → graph-enhanced [num_items, dim]."""
        # Message passing mixes per-edge scores, scatter-max and index_add: run it in fp32
        # even under AMP (half-precision outputs of the projections would not match the
        # float32 messages, and the whole graph pass is cheap next to the PLM).
        with torch.autocast(device_type=text_embeddings.device.type, enabled=False):
            text_embeddings = text_embeddings.float()
            entity = self.entity_states()[: graph.num_entities].float()
            x = torch.cat([text_embeddings, entity], dim=0)
            for layer in self.layers:
                x = layer(x, graph)
            h = x[: graph.num_items]
            gate = torch.sigmoid(self.gate(torch.cat([text_embeddings, h], dim=-1)))
            return self.out_norm(text_embeddings + gate * h)
