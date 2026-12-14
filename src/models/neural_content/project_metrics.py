"""Existing project definitions and slices, accumulated from the very same scores."""

from __future__ import annotations

from array import array
from collections import defaultdict

import numpy as np

from src.evaluation.beyond_accuracy import gini_from_exposure_counts
from src.evaluation.bootstrap import BootstrapSettings, bootstrap_confidence_intervals
from src.evaluation.item_slices import (
    build_item_popularity_groups,
    split_relevant_items_by_catalog_status,
    split_relevant_items_by_popularity,
)


def ranking_metrics(ranked, truth):
    hits = np.fromiter((item in truth for item in ranked), dtype=float, count=len(ranked))
    prefix = np.cumsum(hits)
    dcg = np.cumsum(hits / np.log2(np.arange(len(hits)) + 2))
    positions = np.flatnonzero(hits)
    first = int(positions[0]) + 1 if len(positions) else None
    result = {}
    for k in [5, 10, 20]:
        n = min(k, len(hits))
        found = float(prefix[n - 1]) if n else 0.0
        ideal = (1 / np.log2(np.arange(min(k, len(truth))) + 2)).sum()
        result.update(
            {
                f"NDCG@{k}": float(dcg[n - 1] / ideal) if n and ideal else 0.0,
                f"Recall@{k}": found / max(len(truth), 1),
                f"HitRate@{k}": float(found > 0),
                f"MRR@{k}": 1 / first if first is not None and first <= k else 0.0,
            }
        )
    return result


class ProjectAccumulator:
    def __init__(
        self,
        n_catalog=None,
        train_click_counts=None,
        bootstrap=False,
        seed=0,
        contribution_path=None,
        item_categories=None,
    ):
        self.sums = defaultdict(lambda: defaultdict(float))
        self.counts = defaultdict(int)
        self.users = defaultdict(lambda: array("q"))
        self.values = defaultdict(lambda: array("d" if contribution_path else "f"))
        self.indices = defaultdict(lambda: array("q"))
        self.contribution_path = contribution_path
        self.bootstrap = bootstrap
        self.seed = seed
        self.item_categories = item_categories
        self.quality_sums = defaultdict(float)
        self.quality_counts = defaultdict(int)
        self.click_probability = None
        if contribution_path and train_click_counts is not None:
            click_counts = np.asarray(train_click_counts, dtype=np.float64)
            self.click_probability = (click_counts + 1) / (click_counts.sum() + len(click_counts))
        self.groups = (
            build_item_popularity_groups(train_click_counts)
            if train_click_counts is not None
            else None
        )
        self.exposure = np.zeros(n_catalog, dtype=np.int64) if n_catalog is not None else None
        self.slices = [
            "overall",
            "cold_item",
            "warm_item",
            "cold_user",
            "warm_user",
            "head_item",
            "long_tail_item",
            "zero_click_item",
            "catalog_cold_item",
            "catalog_warm_item",
        ]
        if contribution_path:
            self.slices += ["empty_history", "short_history", "medium_history", "long_history"]
            self.slices += [f"candidate_count_c{i}" for i in range(6)]

    def add(self, row, ranked, truth, metrics):
        if not truth:
            return
        labels = row["labels"]
        candidates = row["candidate_ids"]
        train_mask = row.get("candidate_seen_in_train_mask", [True] * len(candidates))
        user = int(row.get("user_idx", -1))
        cluster = user if user >= 0 else -(self.counts["overall"] + 1)
        length = row.get("history_length", len(row["history_ids"]))
        active = [
            "overall",
            "cold_item" if False in train_mask else "warm_item",
            "cold_user" if length <= 5 or user == -1 else "warm_user",
        ]
        if self.contribution_path:
            active += [
                "empty_history"
                if length == 0
                else "short_history"
                if length <= 5
                else "medium_history"
                if length <= 50
                else "long_history",
                f"candidate_count_c{int(np.searchsorted([5, 20, 50, 100, 200], len(candidates), side='left'))}",
            ]
        truths = split_relevant_items_by_catalog_status(candidates, labels, train_mask)
        if self.groups is not None:
            mapped = {item for item in truth if 0 <= item < len(self.groups.group_codes)}
            truths.update(split_relevant_items_by_popularity(mapped, self.groups.group_codes))
        values = dict.fromkeys(active, metrics)
        values.update(
            {name: ranking_metrics(ranked, items) for name, items in truths.items() if items}
        )
        for name, current in values.items():
            self.counts[name] += 1
            for key, value in current.items():
                self.sums[name][key] += value
            if self.bootstrap or self.contribution_path:
                self.users[name].append(cluster)
                self.values[name].extend([current[k] for k in ["NDCG@10", "Recall@10", "MRR@10"]])
                self.indices[name].append(self.counts["overall"] - 1)
        if self.exposure is not None:
            for item in ranked[:10]:
                if 0 <= item < len(self.exposure):
                    self.exposure[item] += 1
        top = [
            item
            for item in ranked[:10]
            if self.exposure is not None and 0 <= item < len(self.exposure)
        ]
        if top and self.click_probability is not None:
            self.quality_sums["novelty_bits@10"] += float(
                -np.log2(self.click_probability[top]).mean()
            )
            self.quality_counts["novelty_bits@10"] += 1
        if top and self.item_categories is not None:
            categories = np.asarray(self.item_categories)[top]
            categories = categories[categories > 1]
            if len(categories) > 1:
                _, counts = np.unique(categories, return_counts=True)
                self.quality_sums["category_ILD@10"] += float(
                    1 - (counts * (counts - 1)).sum() / (len(categories) * (len(categories) - 1))
                )
                self.quality_counts["category_ILD@10"] += 1

    def finish(self):
        total = self.counts["overall"]
        fields = [
            f"{name}@{k}" for k in [5, 10, 20] for name in ["NDCG", "Recall", "HitRate", "MRR"]
        ]
        result = {"total_evaluated_impressions": total, "slices": {}}
        for name in self.slices:
            count = self.counts[name]
            result["slices"][name] = {
                "count": count,
                "pct": round(100 * count / max(total, 1), 2),
                "metrics": {
                    key: (self.sums[name][key] / count if count else None)
                    if self.contribution_path
                    else round(self.sums[name][key] / max(count, 1), 5)
                    for key in fields
                },
            }
        if self.exposure is not None:
            result["beyond_accuracy"] = {
                "catalog_coverage@10": round(float((self.exposure > 0).mean()), 5),
                "gini_index@10": round(gini_from_exposure_counts(self.exposure), 5),
                "total_catalog_items": len(self.exposure),
                **{
                    key: self.quality_sums[key] / count
                    for key, count in self.quality_counts.items()
                    if count
                },
            }
        if self.groups:
            result["item_popularity_definition"] = {
                "head_fraction_of_clicked_items": 0.20,
                "head_items": self.groups.head_items,
                "long_tail_items": self.groups.long_tail_items,
                "zero_click_items": self.groups.zero_click_items,
            }
        if self.bootstrap and total:
            settings = BootstrapSettings(num_resamples=1000, unit="user", seed=self.seed)
            cis = {
                name: {
                    "count": self.counts[name],
                    "metrics": bootstrap_confidence_intervals(
                        np.frombuffer(self.users[name], dtype=np.int64),
                        np.frombuffer(
                            self.values[name],
                            dtype=np.float64 if self.contribution_path else np.float32,
                        ).reshape(-1, 3),
                        ["NDCG@10", "Recall@10", "MRR@10"],
                        settings,
                    )
                    if self.counts[name]
                    else {},
                }
                for name in self.slices
            }
            result["bootstrap"] = {
                "unit": "user",
                "num_resamples": 1000,
                "confidence_level": 0.95,
                "metrics": cis["overall"]["metrics"],
                "slices": cis,
            }
        if self.contribution_path:
            from pathlib import Path

            from src.models.neural_content.utils import file_hash, write_json

            path = Path(self.contribution_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            arrays = {}
            for name in self.slices:
                arrays[name + "__users"] = np.frombuffer(self.users[name], dtype=np.int64)
                arrays[name + "__indices"] = np.frombuffer(self.indices[name], dtype=np.int64)
                arrays[name + "__metrics"] = np.frombuffer(
                    self.values[name], dtype=np.float64
                ).reshape(-1, 3)
            np.savez_compressed(path, **arrays)
            result["metric_contributions"] = {
                "path": str(path),
                "sha256": file_hash(path),
                "metrics": ["NDCG@10", "Recall@10", "MRR@10"],
                "dtype": "float64",
                "bootstrap_unit": "user",
                "empty_slices": "zero observations; interpret metrics as N/A",
            }
            write_json(path.with_suffix(".manifest.json"), result["metric_contributions"])
        return result
