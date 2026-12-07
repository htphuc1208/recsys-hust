from typing import Any

from src.models.base import BaseRecommender
from src.models.baselines.itemknn import ItemKNNRecommender
from src.models.baselines.popularity import PopularityRecommender
from src.models.baselines.random import RandomRecommender
from src.models.bpr import BPRRecommender
from src.models.cog_news import CoGNewsRecommender
from src.models.content_based import ContentBasedRecommender
from src.models.hybrid import AdaptiveGatingHybrid
from src.models.hybrid.ca_gate import CAGateHybrid
from src.models.matrix_factorization import MatrixFactorizationRecommender
from src.models.sequential import SASRecRecommender

MODEL_REGISTRY: dict[str, type[BaseRecommender]] = {
    "popularity": PopularityRecommender,
    "mostpopular": PopularityRecommender,
    "random": RandomRecommender,
    "itemknn": ItemKNNRecommender,
    "mf": MatrixFactorizationRecommender,
    "matrix_factorization": MatrixFactorizationRecommender,
    "bpr": BPRRecommender,
    "content_based": ContentBasedRecommender,
    "sasrec": SASRecRecommender,
    "hybrid": AdaptiveGatingHybrid,
    "adaptive_hybrid": AdaptiveGatingHybrid,
    "adaptive_gating_hybrid": AdaptiveGatingHybrid,
    "cog_news": CoGNewsRecommender,
    "ca_gate": CAGateHybrid,
    "ca_gate_hybrid": CAGateHybrid,
}


def register_model(name: str):
    """Decorator to register a new model class."""

    def decorator(cls: type[BaseRecommender]):
        MODEL_REGISTRY[name.lower()] = cls
        return cls

    return decorator


def get_model(name: str, **kwargs: Any) -> BaseRecommender:
    """Factory function to instantiate models from config."""
    name_lower = name.lower()
    if name_lower not in MODEL_REGISTRY:
        raise ValueError(
            f"Model '{name}' not found in registry. Available models: {list(MODEL_REGISTRY.keys())}"
        )
    return MODEL_REGISTRY[name_lower](**kwargs)
