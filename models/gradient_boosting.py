"""GradientBoosting classifier – supports binary and 3-class targets."""

import logging
from typing import Optional

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier

from .base import BaseModel

logger = logging.getLogger(__name__)


class GradientBoostingModel(BaseModel):
    name = "GradientBoosting"

    def __init__(
        self,
        n_estimators: int = 400,
        max_depth: int = 5,
        learning_rate: float = 0.05,
        subsample: float = 0.8,
        min_samples_split: int = 10,
        min_samples_leaf: int = 5,
        max_features: str = "sqrt",
        random_state: int = 42,
        **kwargs,
    ):
        self.model = GradientBoostingClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            random_state=random_state,
            **kwargs,
        )

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        logger.info("Training GradientBoosting (%d×%d) …", *X_train.shape)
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
