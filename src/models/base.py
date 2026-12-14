from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd


class BaseRecommender(ABC):
    """Unified interface for all recommender models."""

    def __init__(self, **kwargs: Any):
        self.config = kwargs
        self.is_fitted = False

    @abstractmethod
    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame | None = None) -> "BaseRecommender":
        """Fit model on training interactions."""
        pass

    @abstractmethod
    def predict(self, user_ids: np.ndarray, item_ids: np.ndarray, **kwargs: Any) -> np.ndarray:
        """Pointwise score prediction for (user, item) pairs, with optional context kwargs."""
        pass

    @abstractmethod
    def recommend(
        self,
        user_ids: np.ndarray,
        top_k: int = 10,
        filter_seen: bool = True,
    ) -> dict[int, list[int]]:
        """Generate top-K recommended item IDs for given user IDs.

        Returns:
            Dictionary mapping user_id to list of recommended item_ids.
        """
        pass

    def save(self, path: Any) -> None:
        """Serialize model checkpoint to disk."""
        import pickle
        from pathlib import Path

        file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Any) -> "BaseRecommender":
        """Deserialize model checkpoint from disk (Windows- and CPU-safe)."""
        import io
        import os
        import pathlib
        import pickle
        from pathlib import Path

        try:
            import torch
        except ImportError:
            torch = None

        use_cpu_map = torch is not None and not torch.cuda.is_available()

        class _PortableUnpickler(pickle.Unpickler):
            # Checkpoints trained on Linux/Cloud GPU pickle PosixPath and CUDA tensors;
            # remap PosixPath on Windows and map CUDA storages onto CPU when no GPU exists.
            def find_class(self, module: str, name: str) -> Any:
                if os.name == "nt" and module == "pathlib" and name == "PosixPath":
                    return pathlib.WindowsPath
                if use_cpu_map and module == "torch.storage" and name == "_load_from_bytes":
                    return lambda b: torch.load(
                        io.BytesIO(b), map_location="cpu", weights_only=False
                    )
                return super().find_class(module, name)

        file_path = Path(path)
        with open(file_path, "rb") as f:
            model = _PortableUnpickler(f).load()

        if use_cpu_map and torch is not None and hasattr(model, "__dict__"):
            for attr, value in vars(model).items():
                if isinstance(value, torch.nn.Module):
                    value.to("cpu")
                elif isinstance(value, torch.device) and value.type != "cpu":
                    setattr(model, attr, torch.device("cpu"))
        return model
