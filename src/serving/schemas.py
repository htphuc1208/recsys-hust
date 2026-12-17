from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field

RerankMode = Literal["off", "calibrated", "ua_p3"]


class ReasonCode(str, Enum):
    SIMILAR_TO_RECENT_HISTORY = "SIMILAR_TO_RECENT_HISTORY"
    CONTINUES_RECENT_INTEREST = "CONTINUES_RECENT_INTEREST"
    MATCHES_YOUR_TASTE = "MATCHES_YOUR_TASTE"
    TRENDING_IN_CATEGORY = "TRENDING_IN_CATEGORY"
    POPULAR_NOW = "POPULAR_NOW"
    DIVERSIFIED_FOR_YOU = "DIVERSIFIED_FOR_YOU"


class FallbackReason(str, Enum):
    COLD_USER = "COLD_USER"
    EMPTY_HISTORY = "EMPTY_HISTORY"
    RETRIEVER_TIMEOUT = "RETRIEVER_TIMEOUT"
    RETRIEVER_ERROR = "RETRIEVER_ERROR"
    RANKER_TIMEOUT = "RANKER_TIMEOUT"
    RANKER_ERROR = "RANKER_ERROR"
    RANKER_OVERLOADED = "RANKER_OVERLOADED"


class RequestContext(BaseModel):
    category: str | None = None
    subcategory: str | None = None
    device: str | None = None
    locale: str | None = None


class RecommendationRequest(BaseModel):
    user_id: str | None = Field(default=None, description="External user ID, for example U87243")
    history_news_ids: list[str] = Field(
        default_factory=list,
        max_length=500,
        description="External news IDs ordered from oldest to newest",
    )
    top_k: int = Field(default=10, ge=1, le=500, description="Number of items to recommend")
    filter_seen: bool = Field(
        default=True, description="Whether to filter out previously interacted items"
    )
    context: RequestContext = Field(default_factory=RequestContext)
    diversify: bool | None = Field(
        default=None,
        description="Apply user-adaptive diversity and calibration re-ranking; null uses the server default",
    )
    rerank_mode: RerankMode | None = Field(
        default=None,
        description=(
            "Explicit post-ranking strategy: 'off' (raw PLM-MINER), "
            "'calibrated' (Calibrated-Only cal=0.10, highest NDCG@10=0.4443), "
            "or 'ua_p3' (User-Adaptive diversity & calibration). Overrides diversify when set."
        ),
    )
    explain: bool = Field(
        default=False, description="Return the ranker's mean branch weights (CA-Gate) on top-k"
    )


class RecommendedItem(BaseModel):
    news_id: str
    score: float | None = None
    rank: int = Field(ge=1)
    reason_code: ReasonCode
    reason_evidence: dict[str, Any] = Field(default_factory=dict)


class RecommendationResponse(BaseModel):
    user_id: str | None
    recommendations: list[RecommendedItem]
    model_version: str
    strategy: str
    degraded: bool = False
    fallback_reason: FallbackReason | None = None
    latency_ms: float = Field(ge=0)
    cold_user: bool = Field(default=False, description="User ID unknown to the model")
    diversified: bool = Field(default=False, description="Responsible re-ranking was applied")
    rerank_mode: str = Field(
        default="off", description="Active post-ranking mode applied: off, calibrated, or ua_p3"
    )
    reader_profile: dict[str, Any] | None = Field(
        default=None,
        description="Normalized Shannon category entropy (E_u) and adaptive re-ranking weights",
    )
    branch_weights: dict[str, float] | None = Field(
        default=None, description="Mean gate weight per ranker branch over the returned items"
    )


class EncodeArticleRequest(BaseModel):
    title: str = Field(..., min_length=3, max_length=300, description="Article headline")
    abstract: str = Field(default="", max_length=1500, description="Short article abstract")
    category: str = Field(default="news", max_length=60, description="Primary MIND category")
    subcategory: str = Field(default="", max_length=80, description="Optional subcategory")
    history_news_ids: list[str] = Field(
        default_factory=list,
        max_length=500,
        description="Optional active reader history to score the unseen article against",
    )
    reader_label: str | None = Field(
        default=None, max_length=120, description="Optional display label for the active reader"
    )


class HealthResponse(BaseModel):
    status: str
    version: str


class ReadinessResponse(BaseModel):
    status: str
    model_version: str | None = None
