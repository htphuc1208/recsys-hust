from __future__ import annotations

from pathlib import Path

import numpy as np


class ClassicalLambdaRank:
    """Grouped LightGBM with explicit temporal provenance for neural stacking."""

    def __init__(self, **parameters):
        self.parameters = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "ndcg_eval_at": [5, 10],
            "label_gain": [0, 1],
            "learning_rate": 0.05,
            "num_leaves": 63,
            "n_estimators": 1000,
            "verbosity": -1,
            "n_jobs": 2,
            "random_state": 0,
        }
        self.parameters.update(parameters)
        self.model = None

    @staticmethod
    def validate(x, y, groups):
        x, y, groups = np.asarray(x), np.asarray(y), np.asarray(groups, dtype=int)
        if x.ndim != 2 or len(x) != len(y) or groups.sum() != len(y) or np.any(groups <= 0):
            raise ValueError("Invalid contiguous impression groups")
        if not np.isfinite(x).all() or not np.isin(y, [0, 1]).all():
            raise ValueError("Invalid ranker features/labels")
        return x, y, groups

    def fit(self, x, y, groups, validation=None, early_stopping_rounds=50, neural_provenance=None):
        from lightgbm import LGBMRanker, early_stopping

        x, y, groups = self.validate(x, y, groups)
        if neural_provenance is not None:
            if neural_provenance.get("protocol") not in ["temporal_holdout", "out_of_fold"]:
                raise ValueError("Neural stacking requires temporal holdout or OOF predictions")
            if neural_provenance.get("prediction_split") in ["dev", "test"]:
                raise ValueError("Dev/test labels cannot train a stacking ranker")
            if not neural_provenance.get("train_max_time", "") < neural_provenance.get(
                "prediction_min_time", ""
            ):
                raise ValueError("Neural prediction provenance overlaps neural training")
        self.model = LGBMRanker(**self.parameters)
        kwargs = {}
        if validation is not None:
            vx, vy, vg = self.validate(*validation)
            kwargs = {
                "eval_set": [(vx, vy)],
                "eval_group": [vg],
                "callbacks": [early_stopping(early_stopping_rounds, verbose=False)],
            }
        self.model.fit(x, y, group=groups, **kwargs)
        return self

    def predict(self, x):
        if self.model is None:
            raise RuntimeError("Ranker not fitted")
        return self.model.predict(x)


def export_matching(dataset, matcher, output, maximum_rows=None):
    """Stream rows to CSV, keeping each impression contiguous; a separate groups file."""
    import csv

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    groups = []
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["impression_id", "candidate_id", "label", *matcher.names])
        for row in dataset:
            if row["labels"] is None:
                raise ValueError("Cannot export training features from unlabeled test")
            features = matcher.features(row["history_ids"], row["candidate_ids"])
            groups.append(len(features))
            for candidate, label, values in zip(
                row["candidate_ids"], row["labels"], features, strict=False
            ):
                writer.writerow([row["impression_id"], candidate, label, *values])
            if maximum_rows and sum(groups) >= maximum_rows:
                break
    np.save(output.with_suffix(".groups.npy"), np.asarray(groups, dtype=np.int32))


def weighted_score_fusion(neural, classical, alpha=0.5):
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must lie in [0,1] and be selected on internal validation")
    neural, classical = np.asarray(neural), np.asarray(classical)
    if neural.shape != classical.shape:
        raise ValueError("Score fusion candidate alignment mismatch")

    def standardize(values):
        return (values - values.mean()) / max(float(values.std()), 1e-8)

    return alpha * standardize(neural) + (1 - alpha) * standardize(classical)
