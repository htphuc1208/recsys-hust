"""Accuracy / beyond-accuracy Pareto study: baseline vs static P3 vs UA-P3.

The base model scores each impression once; every reranking variant is applied to the
same scores, so the comparison is perfectly paired. Metrics per variant:

* NDCG@10, MRR@10 (accuracy),
* category diversity@10 (share of top-10 pairs from different categories),
* long-tail exposure@10 (share of top-10 items outside the train head 20%),
* C_KL@10 category miscalibration (Steck 2018; impressions with history only).

Select weights on Temporal Val (Day 6) and report on Dev::

    python -m src.reranking.evaluate_uap3 \\
        --checkpoint artifacts/checkpoints/exp05t_mind_content_subtrain_content_based.pkl \\
        --impressions data/processed/mind_large/temporal/val/impressions \\
        --train-interactions data/processed/mind_large/temporal/subtrain/positive_interactions
"""

from __future__ import annotations

import argparse
import json
import time
from array import array
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.dataset as ds

from src.evaluation.bootstrap import BootstrapSettings
from src.evaluation.compare_models import paired_model_comparison
from src.evaluation.item_slices import HEAD, build_item_popularity_groups
from src.evaluation.ranking_metrics import mrr_at_k, ndcg_at_k
from src.models.base import BaseRecommender
from src.reranking.pipeline import load_item_catalog, load_train_click_counts
from src.reranking.popularity_diversity import PopularityDiversityReranker, RerankingWeights
from src.reranking.user_adaptive import (
    UserAdaptiveReranker,
    category_distribution,
    kl_divergence,
)

METRICS = ("NDCG@10", "MRR@10", "diversity@10", "long_tail@10", "C_KL@10")
DEFAULT_GRID: dict[str, list[Any]] = {
    "p3": [(0.90, 0.08, 0.02), (0.80, 0.15, 0.05), (0.70, 0.20, 0.10)],
    "mmr": [0.85, 0.70],
    "calibrated": [0.05, 0.10, 0.15],
    "ua_p3": [
        (0.90, 0.08, 0.02, 0.00),
        (0.80, 0.15, 0.05, 0.00),
        (0.80, 0.15, 0.05, 0.05),
        (0.80, 0.15, 0.05, 0.10),
        (0.70, 0.20, 0.10, 0.10),
    ],
}


class MMRReranker:
    """Maximal Marginal Relevance (Carbonell & Goldstein, SIGIR 1998).

    Uses non-negative cosine similarity on ``item_embeddings`` when available,
    falling back to exact category match so it works with any base recommender.
    """

    method = "mmr"

    def __init__(
        self,
        categories: list[str],
        lambda_rel: float = 0.80,
        top_k: int = 10,
        item_embeddings: np.ndarray | None = None,
    ) -> None:
        if not 0.0 <= lambda_rel <= 1.0:
            raise ValueError("lambda_rel phải thuộc [0, 1].")
        self.categories = [str(c or "") for c in categories]
        vocab = {name: i for i, name in enumerate(sorted({c for c in self.categories if c}))}
        self.item_category_index = np.asarray(
            [vocab.get(c, -1) for c in self.categories], dtype=np.int64
        )
        self.lambda_rel = float(lambda_rel)
        self.top_k = int(top_k)
        self._unit_embeddings: np.ndarray | None = None
        if item_embeddings is not None:
            vecs = np.asarray(item_embeddings, dtype=np.float32)
            if vecs.ndim == 2 and vecs.shape[0] >= len(self.categories):
                norms = np.linalg.norm(vecs, axis=1, keepdims=True)
                self._unit_embeddings = np.divide(
                    vecs, np.maximum(norms, 1e-12), out=np.zeros_like(vecs), where=norms > 0
                )

    def rerank(
        self,
        candidate_item_idxs: list[int] | np.ndarray,
        relevance_scores: list[float] | np.ndarray,
        top_k: int | None = None,
    ) -> list[int]:
        items = np.asarray(candidate_item_idxs, dtype=np.int64).reshape(-1)
        scores = np.asarray(relevance_scores, dtype=np.float64).reshape(-1)
        if items.size == 0:
            return []
        limit = min(int(top_k if top_k is not None else self.top_k), items.size)
        baseline = np.argsort(-scores, kind="stable")
        spread = scores.max() - scores.min()
        relevance = (scores - scores.min()) / spread if spread > 0 else np.ones(items.size)

        if self._unit_embeddings is not None:
            cand_vecs = self._unit_embeddings[items]
            sim = np.clip(cand_vecs @ cand_vecs.T, 0.0, 1.0).astype(np.float64)
        else:
            cats = self.item_category_index[items]
            sim = ((cats[:, None] == cats[None, :]) & (cats[:, None] >= 0)).astype(np.float64)

        remaining = list(baseline)
        selected: list[int] = []
        max_sim = np.zeros(items.size, dtype=np.float64)
        lam = self.lambda_rel
        for step in range(limit):
            rem = np.asarray(remaining, dtype=np.int64)
            if step == 0:
                mmr_scores = relevance[rem]
            else:
                mmr_scores = lam * relevance[rem] - (1.0 - lam) * max_sim[rem]
            best = int(np.argmax(mmr_scores))
            chosen = remaining.pop(best)
            selected.append(chosen)
            np.maximum(max_sim, sim[:, chosen], out=max_sim)

        chosen_items = [int(items[idx]) for idx in selected]
        chosen_set = set(chosen_items)
        trailing = [int(items[idx]) for idx in baseline if int(items[idx]) not in chosen_set]
        return chosen_items + trailing


def _diversity(categories: list[str]) -> float:
    if len(categories) < 2:
        return 0.0
    counts: dict[str, int] = {}
    for category in categories:
        counts[category] = counts.get(category, 0) + 1
    pairs = len(categories) * (len(categories) - 1) / 2.0
    same = sum(count * (count - 1) / 2.0 for count in counts.values())
    return 1.0 - same / pairs


def build_variants(
    categories: list[str],
    click_counts: np.ndarray,
    grid: dict[str, list[Any]] | None = None,
    *,
    item_embeddings: np.ndarray | None = None,
    entropy_shrinkage: float = 0.0,
) -> dict[str, Any]:
    grid = grid or DEFAULT_GRID
    variants: dict[str, Any] = {"baseline": None}
    for rel, div, tail in grid.get("p3", []):
        variants[f"p3_{rel:.2f}_{div:.2f}_{tail:.2f}"] = PopularityDiversityReranker(
            categories, click_counts, RerankingWeights(rel, div, tail), top_k=10
        )
    for lam in grid.get("mmr", []):
        variants[f"mmr_{float(lam):.2f}"] = MMRReranker(
            categories, lambda_rel=float(lam), top_k=10, item_embeddings=item_embeddings
        )
    for cal in grid.get("calibrated", []):
        variants[f"calibrated_only_cal{float(cal):.2f}"] = UserAdaptiveReranker(
            categories,
            click_counts,
            base_weights=RerankingWeights(1.0, 0.0, 0.0),
            calibration_weight=float(cal),
            top_k=10,
            adaptive=False,
        )
    for rel, div, tail, cal in grid.get("ua_p3", []):
        variants[f"ua_p3_{rel:.2f}_{div:.2f}_{tail:.2f}_cal{cal:.2f}"] = UserAdaptiveReranker(
            categories,
            click_counts,
            base_weights=RerankingWeights(rel, div, tail),
            calibration_weight=cal,
            entropy_shrinkage=entropy_shrinkage,
            top_k=10,
        )
    return variants


def evaluate_rerankers(
    model: BaseRecommender,
    impressions_path: str | Path,
    categories: list[str],
    click_counts: np.ndarray,
    variants: dict[str, Any],
    sample_size: int | None = None,
    num_resamples: int = 500,
) -> dict[str, Any]:
    head_codes = build_item_popularity_groups(click_counts, head_fraction=0.20).group_codes
    vocabulary = {name: i for i, name in enumerate(sorted({c for c in categories if c}))}
    dataset = ds.dataset(str(impressions_path), format="parquet")
    columns = ["user_idx", "history_item_idxs", "candidate_item_idxs", "labels"]

    users = array("q")
    rows: dict[str, array] = {name: array("f") for name in variants}
    kl_users = array("q")
    kl_rows: dict[str, array] = {name: array("f") for name in variants}
    evaluated = 0
    started = time.perf_counter()
    for batch in dataset.to_batches(columns=columns, batch_size=4096):
        data = batch.to_pydict()
        for i in range(len(data["user_idx"])):
            labels = data["labels"][i] or []
            if sum(labels) == 0:
                continue
            candidates = [int(item) for item in data["candidate_item_idxs"][i]]
            history = data["history_item_idxs"][i] or []
            user_idx = int(data["user_idx"][i])
            scores = np.asarray(
                model.predict(
                    np.array([user_idx]), np.asarray(candidates), history_item_idxs=history
                ),
                dtype=np.float64,
            ).reshape(-1)
            truth = {candidates[j] for j, label in enumerate(labels) if int(label) == 1}
            profile = category_distribution(categories, history, vocabulary)
            has_profile = bool(profile.sum() > 0)
            cluster = user_idx if user_idx >= 0 else -(evaluated + 1)
            users.append(cluster)
            if has_profile:
                kl_users.append(cluster)
            for name, reranker in variants.items():
                if reranker is None:
                    ranked = [candidates[j] for j in np.argsort(-scores, kind="stable")]
                elif isinstance(reranker, UserAdaptiveReranker):
                    ranked = reranker.rerank(
                        candidates, scores, top_k=10, history_item_idxs=history
                    )
                else:
                    ranked = reranker.rerank(candidates, scores, top_k=10)
                top = ranked[:10]
                top_categories = [categories[item] for item in top]
                long_tail = float(np.mean(head_codes[np.asarray(top)] != HEAD))
                kl = 0.0
                if has_profile:
                    rec = category_distribution(categories, top, vocabulary)
                    kl = kl_divergence(profile, 0.99 * rec + 0.01 * profile)
                    kl_rows[name].append(kl)
                rows[name].extend(
                    [
                        ndcg_at_k(ranked, truth, 10),
                        mrr_at_k(ranked, truth, 10),
                        _diversity(top_categories),
                        long_tail,
                        kl,
                    ]
                )
            evaluated += 1
            if sample_size is not None and evaluated >= sample_size:
                break
        if sample_size is not None and evaluated >= sample_size:
            break

    settings = BootstrapSettings(num_resamples=num_resamples)
    user_array = np.frombuffer(users, dtype=np.int64)
    kl_user_array = np.frombuffer(kl_users, dtype=np.int64)
    matrices = {
        name: np.frombuffer(values, dtype=np.float32).reshape(-1, len(METRICS))
        for name, values in rows.items()
    }
    kl_matrices = {
        name: np.frombuffer(values, dtype=np.float32).reshape(-1, 1)
        for name, values in kl_rows.items()
    }
    report: dict[str, Any] = {
        "impressions_path": str(impressions_path),
        "evaluated_impressions": evaluated,
        "impressions_with_history": int(kl_user_array.size),
        "eval_time_seconds": round(time.perf_counter() - started, 2),
        "variants": {},
    }
    base = matrices["baseline"]
    for name, matrix in matrices.items():
        means = {metric: round(float(matrix[:, j].mean()), 6) for j, metric in enumerate(METRICS)}
        if kl_matrices[name].size:
            means["C_KL@10"] = round(float(kl_matrices[name].mean()), 6)
        entry: dict[str, Any] = {"means": means}
        if name != "baseline":
            entry["vs_baseline"] = paired_model_comparison(
                user_array, base[:, :4], matrix[:, :4], METRICS[:4], settings
            )
            if kl_matrices[name].size:
                entry["vs_baseline"].update(
                    paired_model_comparison(
                        kl_user_array,
                        kl_matrices["baseline"],
                        kl_matrices[name],
                        ("C_KL@10",),
                        settings,
                    )
                )
        report["variants"][name] = entry
    report["pareto_front"] = pareto_front(report["variants"])
    return report


def pareto_front(
    variants: dict[str, Any], x: str = "diversity@10", y: str = "NDCG@10"
) -> list[str]:
    """Variants not dominated on (accuracy, diversity)."""
    points = {name: (v["means"][x], v["means"][y]) for name, v in variants.items()}
    front = []
    for name, (px, py) in points.items():
        dominated = any(
            (qx >= px and qy >= py) and (qx > px or qy > py)
            for other, (qx, qy) in points.items()
            if other != name
        )
        if not dominated:
            front.append(name)
    return sorted(front, key=lambda name: points[name][0])


def plot_pareto(report: dict[str, Any], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.8, 4.4), dpi=150)
    groups = {
        "baseline": ("#6b7280", "Baseline"),
        "p3": ("#2563eb", "Static P3"),
        "mmr": ("#059669", "MMR"),
        "calibrated": ("#d97706", "Calibrated-only"),
        "ua_p3": ("#dc2626", "UA-P3"),
    }
    for name, entry in report["variants"].items():
        if name == "baseline":
            family = "baseline"
        elif name.startswith("ua"):
            family = "ua_p3"
        elif name.startswith("mmr"):
            family = "mmr"
        elif name.startswith("calibrated"):
            family = "calibrated"
        else:
            family = "p3"
        color, display_label = groups[family]
        ax.scatter(
            entry["means"]["diversity@10"],
            entry["means"]["NDCG@10"],
            color=color,
            s=38,
            label=display_label,
            zorder=3,
        )
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles, strict=False))
    ax.legend(unique.values(), unique.keys(), frameon=False)
    ax.set_xlabel("Category diversity@10")
    ax.set_ylabel("NDCG@10")
    ax.grid(alpha=0.25)
    ax.set_title(f"Accuracy–diversity trade-off ({report['evaluated_impressions']:,} impressions)")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Static P3 vs UA-P3 Pareto evaluation")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--impressions", required=True)
    parser.add_argument("--train-interactions", required=True)
    parser.add_argument("--items-mapping", default="data/processed/mind_large/mappings/items")
    parser.add_argument(
        "--news-paths",
        nargs="*",
        default=[
            "data/processed/mind_large/train/news",
            "data/processed/mind_large/dev/news",
            "data/processed/mind_large/test/news",
        ],
    )
    parser.add_argument("--sample-size", type=int, default=20000)
    parser.add_argument("--num-resamples", type=int, default=500)
    parser.add_argument("--entropy-shrinkage", type=float, default=5.0)
    parser.add_argument("--output", default="reports/reranking/uap3_pareto_val.json")
    args = parser.parse_args()

    categories = load_item_catalog(args.items_mapping, args.news_paths)
    click_counts = load_train_click_counts(args.train_interactions, len(categories))
    model = BaseRecommender.load(args.checkpoint)
    item_embeddings = getattr(model, "item_factors", None)
    variants = build_variants(
        categories,
        click_counts,
        item_embeddings=item_embeddings,
        entropy_shrinkage=args.entropy_shrinkage,
    )
    report = evaluate_rerankers(
        model,
        args.impressions,
        categories,
        click_counts,
        variants,
        sample_size=args.sample_size,
        num_resamples=args.num_resamples,
    )
    report["checkpoint"] = args.checkpoint
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    plot_pareto(report, output.with_suffix(".png"))
    lines = [
        "| Variant | NDCG@10 | Div@10 | LT@10 | C_KL@10 | ΔNDCG (CI) |",
        "|---|---|---|---|---|---|",
    ]
    for name, entry in report["variants"].items():
        m = entry["means"]
        delta = entry.get("vs_baseline", {}).get("NDCG@10")
        delta_text = (
            f"{delta['delta']:+.4f} [{delta['delta_ci'][0]:+.4f}, {delta['delta_ci'][1]:+.4f}]"
            if delta
            else "—"
        )
        lines.append(
            f"| {name} | {m['NDCG@10']:.4f} | {m['diversity@10']:.4f} | {m['long_tail@10']:.4f}"
            f" | {m['C_KL@10']:.4f} | {delta_text} |"
        )
    lines.append("")
    lines.append(f"Pareto front: {', '.join(report['pareto_front'])}")
    output.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
