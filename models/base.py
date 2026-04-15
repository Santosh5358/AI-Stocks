"""
Abstract base class for all prediction models.
Supports both binary (UP/DOWN) and 3-class (SELL/HOLD/BUY) tasks.
"""

import abc
import logging
import os
import pickle
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

SAVED_MODELS_DIR = os.path.join(os.path.dirname(__file__), "saved")
os.makedirs(SAVED_MODELS_DIR, exist_ok=True)

TARGET_NAMES_BIN = ["DOWN", "UP"]
TARGET_NAMES_3CL = ["SELL", "HOLD", "BUY"]


class BaseModel(abc.ABC):
    """Interface every model must implement."""

    name: str = "BaseModel"

    @abc.abstractmethod
    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: Optional[np.ndarray] = None,
            y_val: Optional[np.ndarray] = None):
        ...

    @abc.abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        ...

    @abc.abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        ...

    def save(self, path: Optional[str] = None):
        path = path or os.path.join(SAVED_MODELS_DIR, f"{self.name}.pkl")
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info("Saved %s → %s", self.name, path)

    @classmethod
    def load(cls, path: str) -> "BaseModel":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        logger.info("Loaded model from %s", path)
        return obj
