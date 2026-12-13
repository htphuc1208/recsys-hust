"""Typed serving configuration loaded from YAML and environment variables."""

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from src.indexing.types import RetrievalSource


class SourceConfig(BaseModel):
    enabled: bool = True
    limit: int = Field(ge=1, le=10_000)
    weight: float = Field(default=1.0, gt=0)
    timeout_ms: int = Field(default=50, ge=1, le=60_000)
    multi_interest_k: int = Field(default=1, ge=1, le=32)


class RetrievalConfig(BaseModel):
    target_candidates: int = Field(default=800, ge=1)
    min_candidates: int = Field(default=500, ge=1)
    max_candidates: int = Field(default=1000, ge=1)
    rrf_constant: int = Field(default=60, ge=1)
    # Shared by all in-flight requests; each request submits one task per enabled source.
    max_workers: int = Field(default=16, ge=1, le=512)
    sources: dict[RetrievalSource, SourceConfig]

    @model_validator(mode="after")
    def validate_candidate_limits(self) -> "RetrievalConfig":
        if not self.min_candidates <= self.target_candidates <= self.max_candidates:
            raise ValueError(
                "candidate limits must satisfy min_candidates <= target_candidates "
                "<= max_candidates"
            )
        if RetrievalSource.POPULAR not in self.sources:
            raise ValueError("a popular source is required for deterministic fallback")
        return self


class RerankServingConfig(BaseModel):
    """Responsible re-ranking stage (P3 / UA-P3) applied after the ranker."""

    enabled: bool = True  # Loaded at startup when the bundle ships rerank metadata.
    default_on: bool = False  # Used when a request does not set ``diversify``.
    method: Literal["p3", "ua_p3"] = "p3"
    relevance: float = Field(default=0.80, ge=0.0, le=1.0)
    diversity: float = Field(default=0.15, ge=0.0, le=1.0)
    long_tail: float = Field(default=0.05, ge=0.0, le=1.0)
    calibration: float = Field(default=0.0, ge=0.0, le=1.0)
    entropy_shrinkage: float = Field(default=0.0, ge=0.0)
    pool_size: int = Field(default=50, ge=1, le=10_000)

    @model_validator(mode="after")
    def validate_weights(self) -> "RerankServingConfig":
        if abs(self.relevance + self.diversity + self.long_tail - 1.0) > 1e-6:
            raise ValueError("relevance + diversity + long_tail must equal 1")
        return self


class ServingConfig(BaseModel):
    bundle_dir: Path = Path("artifacts/serving/current")
    retrieval: RetrievalConfig
    rank_timeout_ms: int = Field(default=100, ge=1, le=60_000)
    rerank_limit: int = Field(default=200, ge=1, le=10_000)
    rank_workers: int = Field(default=8, ge=1, le=256)
    # Upper bound on ranker tasks in flight, *including* tasks orphaned by a timeout
    # (Future.cancel() cannot stop a running task). Excess requests skip the ranker.
    rank_max_inflight: int | None = Field(default=None, ge=1, le=4096)
    # End-to-end budget for retrieval + ranking; the ranker only gets what is left.
    request_deadline_ms: int | None = Field(default=None, ge=1, le=60_000)
    warmup: bool = True
    # Threads per FAISS/BLAS/torch call. Requests already run in parallel, so >1 oversubscribes.
    intra_op_threads: int = Field(default=1, ge=1, le=256)
    reranking: RerankServingConfig = Field(default_factory=RerankServingConfig)


def load_serving_config(path: str | Path | None = None) -> ServingConfig:
    """Load serving settings, allowing deployment paths to come from env vars."""
    config_path = Path(path or os.getenv("SERVING_CONFIG", "configs/serving/mind_production.yaml"))
    with config_path.open(encoding="utf-8") as file:
        payload = yaml.safe_load(file) or {}

    bundle_override = os.getenv("MODEL_BUNDLE_DIR")
    if bundle_override:
        payload["bundle_dir"] = bundle_override
    return ServingConfig.model_validate(payload)
