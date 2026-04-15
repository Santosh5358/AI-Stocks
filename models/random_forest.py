"""RandomForest classifier – supports binary and 3-class targets."""

import logging
from typing import Optional

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from .base import BaseModel

logger = logging.getLogger(__name__)


class RandomForestModel(BaseModel):
    name = "RandomForest"

    def __init__(
        self,
        n_estimators: int = 500,
        max_depth: Optional[int] = 12,
        min_samples_split: int = 10,
        min_samples_leaf: int = 5,
        random_state: int = 42,
        class_weight: str = "balanced",
        n_jobs: int = -1,
        **kwargs,
    ):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state, class_weight=class_weight,
            n_jobs=n_jobs, **kwargs,
        )

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        logger.info("Training RandomForest (%d×%d) …", *X_train.shape)
        self.model.fit(X_train, y_train)
        logger.info("  train acc: %.4f", self.model.score(X_train, y_train))
        if X_val is not None:
            logger.info("  val   acc: %.4f", self.model.score(X_val, y_val))
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def feature_importances(self):
        return self.model.feature_importances_
