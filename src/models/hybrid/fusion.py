"""Signal-aware score fusion helpers shared by the hybrid rankers.

The old hybrid z-scored every branch over every candidate, including candidates on which
a branch has *no* signal (BPR/SASRec return 0 for never-trained items, Content returns 0
for an empty history). Those zeros were then mapped to arbitrary z-values that pushed cold
items around. Here a branch only contributes on candidates where it actually has signal;
the remaining branches are renormalized per candidate (hard masking).
"""

from __future__ import annotations

from typing import Any

import numpy as np


def masked_standardize(scores: np.ndarray, available: np.ndarray) -> np.ndarray:
    """Z-score ``scores`` using only available entries; unavailable entries become 0."""
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    mask = np.asarray(available, dtype=bool).reshape(-1) & np.isfinite(values)
    out = np.zeros(values.size, dtype=np.float64)
    count = int(mask.sum())
    if count == 0:
        return out
    selected = values[mask]
    if count == 1:
        return out  # A single score carries no ranking information.
    std = float(selected.std())
    if std > 1e-6:
        out[mask] = (selected - selected.mean()) / std
        return out
    spread = float(selected.max() - selected.min())
    if spread > 1e-6:
        out[mask] = (selected - selected.min()) / spread - 0.5
    return out


def _valid_history(history: Any, upper: int | None) -> bool:
    if history is None:
        return False
    items = np.asarray(history, dtype=np.int64).reshape(-1)
    if upper is not None:
        items = items[(items >= 0) & (items < upper)]
    else:
        items = items[items >= 0]
    return items.size > 0


def _observed_items(model: Any, candidates: np.ndarray) -> np.ndarray:
    mask = getattr(model, "observed_item_mask", None)
    upper = getattr(model, "num_items", None) or None
    inside = candidates >= 0
    if upper:
        inside &= candidates < int(upper)
    if mask is None or len(mask) == 0:
        return inside
    result = inside & (candidates < len(mask))
    result[result] = np.asarray(mask, dtype=bool)[candidates[result]]
    return result


def is_sequential_branch(model: Any) -> bool:
    return callable(getattr(model, "encode_history", None))


def is_content_branch(model: Any) -> bool:
    return hasattr(model, "feature_dir") and hasattr(model, "feature_weights")


def branch_signal_mask(
    model: Any,
    user_idx: int | None,
    candidates: np.ndarray,
    history: Any,
) -> np.ndarray:
    """Boolean mask of candidates on which ``model`` produces a genuine (non-fallback) score."""
    items = np.asarray(candidates, dtype=np.int64).reshape(-1)
    if model is None:
        return np.zeros(items.size, dtype=bool)
    custom = getattr(model, "signal_mask", None)
    if callable(custom):  # branches that know their own coverage (CoG-News, priors)
        return np.asarray(custom(user_idx, items, history), dtype=bool).reshape(-1)
    if is_content_branch(model):
        upper = getattr(model, "num_items", 0) or None
        inside = (items >= 0) & (items < upper) if upper else items >= 0
        has_profile = _valid_history(history, upper)
        if history is None and user_idx is not None and user_idx >= 0:
            has_profile = bool(len(getattr(model, "_get_train_history", lambda _u: [])(user_idx)))
        if has_profile or getattr(model, "cold_user_strategy", "zero") == "popularity":
            return inside
        return np.zeros(items.size, dtype=bool)
    if is_sequential_branch(model):
        upper = getattr(model, "num_items", 0) or None
        if not _valid_history(history, upper):
            return np.zeros(items.size, dtype=bool)
        return _observed_items(model, items)
    # Collaborative (BPR/MF) and popularity-like branches: signal only on trained items.
    return _observed_items(model, items)


def renormalize_weights(weights: np.ndarray, available: np.ndarray) -> np.ndarray:
    """Zero the weights of unavailable branches and rescale each row to sum to 1."""
    masked = np.asarray(weights, dtype=np.float64) * np.asarray(available, dtype=bool)
    totals = masked.sum(axis=1, keepdims=True)
    return np.divide(masked, totals, out=np.zeros_like(masked), where=totals > 0)
