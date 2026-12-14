from __future__ import annotations

import math

import numpy as np
import torch


def move_batch(value, device, non_blocking=False):
    if isinstance(value, torch.Tensor):
        if torch.device(device).type == "cpu" and value.dtype == torch.float16:
            value = value.float()
        return value.to(device, non_blocking=non_blocking)
    if isinstance(value, dict):
        return {k: move_batch(v, device, non_blocking) for k, v in value.items()}
    return value


def pin_tensors(value):
    if isinstance(value, torch.Tensor):
        return value.pin_memory()
    if isinstance(value, dict):
        return {k: pin_tensors(v) for k, v in value.items()}
    return value


class ImpressionCollator:
    def __init__(self, feature_store, lexical=None, pin_memory=False, time_context=False):
        self.store, self.lexical = feature_store, lexical
        self.pin_memory, self.time_context = pin_memory, time_context

    def __call__(self, rows):
        b = len(rows)
        h = max(1, max(len(r["history_ids"]) for r in rows))
        c = max(1, max(len(r["candidate_ids"]) for r in rows))
        histories, candidates = np.full((b, h), -1, np.int64), np.full((b, c), -1, np.int64)
        hm, cm, positive = np.zeros((b, h), bool), np.zeros((b, c), bool), np.zeros((b, c), bool)
        labels = np.zeros((b, c), np.float32)
        time_features = np.zeros((b, 6), np.float32)
        lexical = np.zeros((b, c, len(self.lexical.names) if self.lexical else 0), np.float32)
        for i, row in enumerate(rows):
            hi, ci = row["history_ids"], row["candidate_ids"]
            histories[i, : len(hi)], candidates[i, : len(ci)] = hi, ci
            hm[i, : len(hi)] = [0 <= x < self.store.n_items for x in hi]
            # Unknown candidates are real candidate slots, with zero content.
            cm[i, : len(ci)] = True
            if row.get("labels") is not None:
                labels[i, : len(ci)] = row["labels"]
                positive[i, : len(ci)] = np.asarray(row["labels"]) > 0
            if self.lexical:
                lexical[i, : len(ci)] = (
                    self.lexical.features_for_row(row)
                    if hasattr(self.lexical, "features_for_row")
                    else self.lexical.features(hi, ci)
                )
            timestamp = row.get("timestamp") if self.time_context else None
            if timestamp is not None:
                if isinstance(timestamp, str):
                    from datetime import datetime

                    timestamp = datetime.fromisoformat(timestamp)
                hour, day = timestamp.hour, timestamp.weekday()
                time_features[i] = [
                    hour / 23,
                    day / 6,
                    math.sin(2 * math.pi * hour / 24),
                    math.cos(2 * math.pi * hour / 24),
                    math.sin(2 * math.pi * day / 7),
                    math.cos(2 * math.pi * day / 7),
                ]
        result = {
            "history": self.store.gather(histories),
            "candidates": self.store.gather(candidates),
            "history_mask": torch.from_numpy(hm),
            "candidate_mask": torch.from_numpy(cm),
            "labels": torch.from_numpy(labels),
            "positive_mask": torch.from_numpy(positive),
            "history_ids": histories,
            "candidate_ids": candidates,
            "rows": rows,
            "lexical": torch.from_numpy(lexical),
            "time_context": torch.from_numpy(time_features),
        }
        return pin_tensors(result) if self.pin_memory else result
