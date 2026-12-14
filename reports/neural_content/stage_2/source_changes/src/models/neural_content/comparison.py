from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.evaluation.bootstrap import BootstrapSettings, bootstrap_confidence_intervals
from src.evaluation.ranking_metrics import ndcg_at_k


def compare_predictions(baseline_path, new_path):
    def read(path):
        result = {}
        with Path(path).open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                # Matching vectors are not used by paired ranking comparisons.
                row.pop("matching_features", None)
                key = str(row["impression_id"])
                if key in result:
                    raise ValueError("Duplicate impression in prediction export")
                result[key] = row
        return result

    a, b = read(baseline_path), read(new_path)
    if a.keys() != b.keys() or not a:
        raise ValueError("Paired comparison requires identical nonempty impression sets")
    scores, users, codes = [], [], {}
    for key in a:
        left, right = a[key], b[key]
        if any(left.get(k) != right.get(k) for k in ["candidate_ids", "labels", "user_id"]):
            raise ValueError("Paired candidate/label/user alignment mismatch")
        truth = {i for i, y in zip(left["candidate_ids"], left["labels"], strict=False) if y == 1}
        if not truth:
            continue
        values = []
        for row in [left, right]:
            ranked = np.asarray(row["candidate_ids"])[
                np.argsort(-np.asarray(row["scores"]), kind="stable")
            ].tolist()
            values.append(ndcg_at_k(ranked, truth, 10))
        scores.append(values)
        users.append(codes.setdefault(left["user_id"], len(codes)))
    values = np.asarray(scores)
    if not len(values):
        raise ValueError("No positive impressions available for project comparison")
    delta = values[:, 1] - values[:, 0]
    ci = bootstrap_confidence_intervals(
        np.asarray(users),
        delta[:, None],
        ["delta_ndcg_at_10"],
        BootstrapSettings(num_resamples=1000, unit="user", seed=0),
    )
    baseline, new = values.mean(0)
    return {
        "baseline_ndcg": float(baseline),
        "new_model_ndcg": float(new),
        "absolute_delta": float(new - baseline),
        "relative_improvement_percent": float((new - baseline) / baseline * 100)
        if baseline
        else None,
        "paired_user_ci": ci,
        "number_of_paired_users": len(codes),
        "number_of_paired_impressions": len(values),
        "bootstrap_unit": "user",
        "seed_variability": "separate; not estimated by this CI",
    }
