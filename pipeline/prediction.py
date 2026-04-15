"""
pipeline/prediction.py
=======================
Live prediction interface.  Orchestrates data ingestion, feature engineering,
and model inference for a given ticker.  Designed to be called by the
dashboard or any other consumer.
"""

from __future__ import annotations
import logging
from typing import Dict, Optional

import numpy as np
import pandas as pd

from pipeline.data_ingestion import DataIngestion
from pipeline.feature_engineering import FeatureEngine
from pipeline.model_training import ModelTrainer

logger = logging.getLogger(__name__)


class Predictor:
    """
    High-level prediction interface.

    Usage:
        pred = Predictor()
        result = pred.predict("RELIANCE.NS")
        # result = {
        #     "ticker": "RELIANCE.NS",
        #     "direction": "UP" or "DOWN",
        #     "probability": 0.63,
        #     "confidence": "high" / "medium" / "low",
        #     "model_probabilities": {"xgboost": 0.65, "gbm": 0.60, ...},
        #     "agreement": 4,       # how many of 5 models agree
        #     "meta_accuracy": 0.72, # OOF accuracy from training
        # }
    """

    def __init__(self, lookback_days: int = 500, use_mlp: bool = True):
        self.lookback = lookback_days
        self.use_mlp = use_mlp
        self._trainers: Dict[str, ModelTrainer] = {}

    def _get_trainer(self, ticker: str) -> ModelTrainer:
        """Load or create a ModelTrainer for the ticker."""
        if ticker not in self._trainers:
            trainer = ModelTrainer(use_mlp=self.use_mlp)
            if trainer.load(ticker):
                logger.info(f"Loaded saved model for {ticker}")
            else:
                logger.info(f"No saved model for {ticker} — will train on the fly")
                trainer = None
            self._trainers[ticker] = trainer
        return self._trainers[ticker]

    def predict(self, ticker: str, retrain: bool = False) -> Dict:
        """
        Generate a directional prediction for the next trading day.

        Args:
            ticker:  e.g. "RELIANCE.NS"
            retrain: Force retraining even if saved model exists.

        Returns:
            Dict with prediction details.
        """
        try:
            # ── 1. Ingest data ───────────────────────────────────────
            ingestion = DataIngestion(ticker=ticker, lookback_days=self.lookback)
            df, fundamentals = ingestion.run(horizon=3, dead_zone=0.005)

            if df is None or len(df) < 100:
                return {"ticker": ticker, "error": "Insufficient data",
                        "rows": 0 if df is None else len(df)}

            # ── 2. Engineer features ─────────────────────────────────
            engine = FeatureEngine()
            df = engine.build_features(df)

            feature_cols = engine.get_feature_columns(df)
            if len(feature_cols) < 10:
                return {"ticker": ticker, "error": "Too few features",
                        "n_features": len(feature_cols)}

            # ── 3. Get or train model ────────────────────────────────
            trainer = self._get_trainer(ticker)

            if trainer is None or retrain:
                trainer = ModelTrainer(use_mlp=self.use_mlp)

                # Train on all data except last row
                train_df = df.iloc[:-1].copy()
                metrics = trainer.train(train_df, feature_cols, target_col="Target")
                trainer.save(ticker)
                self._trainers[ticker] = trainer
                logger.info(f"Trained model for {ticker}: {metrics}")

            # ── 4. Predict on latest row ─────────────────────────────
            latest = df.iloc[[-1]]  # DataFrame with 1 row
            result = trainer.predict(latest)

            if "error" in result:
                return {"ticker": ticker, **result}

            prob = float(result["probability"][0])
            direction = result["direction"][0]
            model_probs = {k: float(v[0]) for k, v in result["model_probabilities"].items()}

            # Agreement: how many base models agree with meta prediction
            pred_val = 1 if direction == "UP" else 0
            agreement = sum(
                1 for p in model_probs.values()
                if (p >= 0.5) == (pred_val == 1)
            )
            total_models = len(model_probs)

            # Confidence tier — calibrated for isotonic-adjusted probabilities
            # With calibration, probabilities are more realistic (less extreme)
            if prob >= 0.65 or prob <= 0.35:
                confidence = "high"
            elif prob >= 0.57 or prob <= 0.43:
                confidence = "medium"
            else:
                confidence = "low"

            meta_acc = trainer.oof_metrics.get("meta_oof_accuracy", None)

            return {
                "ticker": ticker,
                "direction": direction,
                "probability": round(prob, 4),
                "confidence": confidence,
                "model_probabilities": model_probs,
                "agreement": agreement,
                "total_models": total_models,
                "meta_accuracy": meta_acc,
                "n_features": len(trainer.selected_features),
                "latest_date": str(latest.index[-1]),
            }

        except Exception as e:
            logger.exception(f"Prediction failed for {ticker}")
            return {"ticker": ticker, "error": str(e)}

    def predict_batch(self, tickers: list[str],
                       retrain: bool = False) -> pd.DataFrame:
        """
        Run predictions for multiple tickers.
        Returns a DataFrame sorted by probability descending.
        """
        results = []
        for t in tickers:
            r = self.predict(t, retrain=retrain)
            results.append(r)

        df = pd.DataFrame(results)
        if "probability" in df.columns:
            df = df.sort_values("probability", ascending=False).reset_index(drop=True)
        return df


def quick_predict(ticker: str) -> Dict:
    """One-liner convenience function."""
    return Predictor().predict(ticker)
