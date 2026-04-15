"""XGBoost classifier – supports binary and 3-class targets."""

import logging
from typing import Optional

import numpy as np

from .base import BaseModel

logger = logging.getLogger(__name__)

try:
    import xgboost as xgb
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False
    logger.warning("xgboost not installed")


class XGBoostModel(BaseModel):
    name = "XGBoost"

    def __init__(
        self,
        n_estimators: int = 500,
        max_depth: int = 6,
        learning_rate: float = 0.05,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_alpha: float = 0.1,
        reg_lambda: float = 1.0,
        random_state: int = 42,
        use_gpu: bool = False,
        num_classes: int = 2,
        **kwargs,
    ):
        if not _HAS_XGB:
            raise ImportError("pip install xgboost")

        objective = "multi:softprob" if num_classes > 2 else "binary:logistic"
        eval_metric = "mlogloss" if num_classes > 2 else "logloss"

        extra = {}
        if num_classes > 2:
            extra["num_class"] = num_classes

        self.model = xgb.XGBClassifier(
            n_estimators=n_estimators, max_depth=max_depth,
            learning_rate=learning_rate, subsample=subsample,
            colsample_bytree=colsample_bytree, reg_alpha=reg_alpha,
            reg_lambda=reg_lambda, random_state=random_state,
            device="gpu" if use_gpu else "cpu",
            objective=objective, eval_metric=eval_metric,
            use_label_encoder=False, **extra, **kwargs,
        )

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        logger.info("Training XGBoost (%d×%d) …", *X_train.shape)
        kw = {}
        if X_val is not None:
            kw["eval_set"] = [(X_val, y_val)]
            kw["verbose"] = False
        self.model.fit(X_train, y_train, **kw)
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
