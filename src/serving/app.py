import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool
from starlette.staticfiles import StaticFiles

from src.serving.config import load_serving_config
from src.serving.pipeline import RecommendationPipeline
from src.serving.resources import ServingResources
from src.serving.schemas import (
    EncodeArticleRequest,
    HealthResponse,
    ReadinessResponse,
    RecommendationRequest,
    RecommendationResponse,
)

logger = logging.getLogger(__name__)


def create_app(pipeline: RecommendationPipeline | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        resources: ServingResources | None = None
        if pipeline is not None:
            app.state.pipeline = pipeline
            app.state.load_error = None
        else:
            try:
                resources = ServingResources.load(load_serving_config())
                app.state.pipeline = RecommendationPipeline(resources)
                app.state.load_error = None
            except Exception as exc:  # noqa: BLE001 - liveness remains available
                logger.exception("Serving bundle failed to load")
                app.state.pipeline = None
                app.state.load_error = type(exc).__name__
        app.state.live_encoder = None
        yield
        if resources is not None:
            resources.close()

    api = FastAPI(
        title="RecSys HUST Recommendation API",
        description="Two-stage recommendation inference service",
        version="0.2.0",
        lifespan=lifespan,
    )

    static_dir = Path(__file__).parent / "static"
    if static_dir.exists():
        api.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @api.get("/", response_class=FileResponse)
    def index() -> FileResponse:
        index_file = static_dir / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="Web UI not found")
        return FileResponse(str(index_file))

    @api.get("/health", response_model=HealthResponse)
    def health_check() -> HealthResponse:
        return HealthResponse(status="healthy", version="0.2.0")

    @api.get("/ready", response_model=ReadinessResponse)
    def readiness(request: Request) -> ReadinessResponse:
        active_pipeline = request.app.state.pipeline
        if active_pipeline is None:
            raise HTTPException(status_code=503, detail="Recommendation resources are not ready")
        return ReadinessResponse(
            status="ready",
            model_version=active_pipeline.resources.manifest.model_version,
        )

    @api.get("/api/personas")
    def sample_personas() -> list[dict]:
        from src.serving.metadata import get_sample_personas

        return get_sample_personas()

    @api.get("/api/demo-presets")
    def demo_presets(request: Request) -> list[dict]:
        """Curated 1-click multi-interest presets drawn from the active catalog."""
        active_pipeline = request.app.state.pipeline
        if active_pipeline is None:
            return []
        resources = active_pipeline.resources
        reranker = resources.reranker
        counts = resources.train_click_counts
        if reranker is None or counts is None or not hasattr(reranker, "categories"):
            return []
        categories = reranker.categories
        idx_to_news = resources.mappings.idx_to_news

        def _pick(cat: str, k: int) -> list[str]:
            cands = [
                (int(counts[i]), idx_to_news[i])
                for i, c in enumerate(categories)
                if c == cat and counts[i] >= 1 and i in idx_to_news
            ]
            cands.sort(key=lambda x: -x[0])
            return [nid for _, nid in cands[5 : 5 + k]]

        sports = _pick("sports", 3)
        finance = _pick("finance", 3)
        health = _pick("health", 3)
        travel = _pick("travel", 3)
        mixed_sf = [nid for pair in zip(sports, finance, strict=False) for nid in pair]
        mixed_ht = [nid for pair in zip(health, travel, strict=False) for nid in pair]
        from src.serving.metadata import get_news_metadata_batch

        meta = get_news_metadata_batch(mixed_sf + mixed_ht)
        presets: list[dict] = []
        if mixed_sf:
            presets.append(
                {
                    "id": "PRESET_SPORTS_FINANCE",
                    "name": "Trộn Thể thao + Tài chính (6 bài)",
                    "avatar": "⚡",
                    "description": "Kiểm chứng đa sở thích (Multi-Interest): 3 bài Thể thao xen kẽ 3 bài Tài chính.",
                    "history_news_ids": mixed_sf,
                    "history": [meta[nid] for nid in mixed_sf if nid in meta],
                }
            )
        if mixed_ht:
            presets.append(
                {
                    "id": "PRESET_HEALTH_TRAVEL",
                    "name": "Trộn Sức khỏe + Du lịch (6 bài)",
                    "avatar": "🧭",
                    "description": "Kiểm chứng đa sở thích: 3 bài Sức khỏe xen kẽ 3 bài Du lịch.",
                    "history_news_ids": mixed_ht,
                    "history": [meta[nid] for nid in mixed_ht if nid in meta],
                }
            )
        return presets

    @api.post("/api/encode-article")
    async def encode_unseen_article(payload: EncodeArticleRequest, request: Request) -> dict:
        """Encode a brand-new unseen article via 29 MB delta weights and score it live."""
        active_pipeline = request.app.state.pipeline
        if active_pipeline is None:
            raise HTTPException(status_code=503, detail="Recommendation resources are not ready")
        if request.app.state.live_encoder is None:
            from src.serving.live_encoder import LiveArticleEncoder

            request.app.state.live_encoder = LiveArticleEncoder()
        encoder = request.app.state.live_encoder
        try:
            return await run_in_threadpool(
                encoder.encode_and_score,
                active_pipeline.resources,
                title=payload.title,
                abstract=payload.abstract,
                category=payload.category,
                subcategory=payload.subcategory,
                active_history=payload.history_news_ids,
                active_label=payload.reader_label,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Live unseen-article encoding failed")
            raise HTTPException(status_code=500, detail="Live article encoding failed") from exc

    @api.post("/recommend", response_model=RecommendationResponse)
    async def recommend(payload: RecommendationRequest, request: Request) -> RecommendationResponse:
        active_pipeline = request.app.state.pipeline
        if active_pipeline is None:
            raise HTTPException(status_code=503, detail="Recommendation resources are not ready")
        try:
            return await run_in_threadpool(active_pipeline.recommend, payload)
        except Exception as exc:
            logger.exception("Recommendation request failed")
            raise HTTPException(status_code=500, detail="Recommendation request failed") from exc

    @api.post("/api/recommend-rich")
    async def recommend_rich(payload: RecommendationRequest, request: Request) -> dict:
        active_pipeline = request.app.state.pipeline
        if active_pipeline is None:
            raise HTTPException(status_code=503, detail="Recommendation resources are not ready")
        try:
            resp: RecommendationResponse = await run_in_threadpool(
                active_pipeline.recommend, payload
            )
            data = resp.model_dump()
            from src.serving.metadata import get_news_metadata_batch

            recs = data.get("recommendations", [])
            rec_ids = [item["news_id"] for item in recs]
            matched_ids = [
                item["reason_evidence"]["matched_history_news_id"]
                for item in recs
                if isinstance(item.get("reason_evidence"), dict)
                and item["reason_evidence"].get("matched_history_news_id")
            ]
            meta = get_news_metadata_batch(rec_ids + matched_ids)
            counts = active_pipeline.resources.train_click_counts
            news_to_idx = active_pipeline.resources.mappings.news_to_idx
            for item in recs:
                nid = item["news_id"]
                item["article"] = meta.get(
                    nid,
                    {
                        "title": f"Bản tin {nid}",
                        "category": "news",
                        "subcategory": "",
                        "abstract": "Thông tin bài viết từ hệ thống gợi ý RecSys HUST.",
                        "url": "#",
                    },
                )
                if counts is not None and nid in news_to_idx:
                    idx = news_to_idx[nid]
                    if 0 <= idx < counts.size:
                        c = int(counts[idx])
                        item["train_clicks"] = c
                        item["is_cold_article"] = c == 0
                ev = item.get("reason_evidence") or {}
                matched_nid = ev.get("matched_history_news_id")
                if matched_nid and matched_nid in meta:
                    item["matched_history_article"] = {
                        "news_id": matched_nid,
                        "title": meta[matched_nid].get("title", matched_nid),
                        "category": meta[matched_nid].get("category", "news"),
                    }
            return data
        except Exception as exc:
            logger.exception("Rich recommendation request failed")
            raise HTTPException(status_code=500, detail="Rich recommendation failed") from exc

    return api


app = create_app()
