"""
pipeline/model_training.py
===========================
Walk-forward CV training with stacking meta-learner.
Models: XGBoost, LightGBM-like GBM, Ridge, PyTorch MLP.
Ensemble: LogisticRegression meta-learner on OOF predictions (stacking).
"""

from __future__ import annotations
import logging
import pickle
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
)

from pipeline.walk_forward import WalkForwardValidator

logger = logging.getLogger(__name__)

MODEL_DIR = Path(__file__).resolve().parent.parent / "saved_models_v3"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════
#  BASE MODELS
# ══════════════════════════════════════════════════════════════════════

def _build_xgboost(tuned_params: dict | None = None, **kwargs):
    """XGBoost classifier with good defaults for stock prediction."""
    from xgboost import XGBClassifier
    defaults = dict(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.7,
        min_child_weight=10,
        gamma=0.1,
        reg_alpha=0.1,
        reg_lambda=1.0,
        scale_pos_weight=1.0,
        eval_metric="logloss",
        random_state=42,
        n_jobs=1,
    )
    if tuned_params:
        defaults.update(tuned_params)
    defaults.update(kwargs)
    return XGBClassifier(**defaults)


def _build_gbm(tuned_params: dict | None = None, **kwargs):
    """Sklearn GradientBoosting -- strong & stable."""
    defaults = dict(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        min_samples_leaf=20,
        max_features=0.7,
        random_state=43,
    )
    if tuned_params:
        defaults.update(tuned_params)
    defaults.update(kwargs)
    return GradientBoostingClassifier(**defaults)


def _build_rf(tuned_params: dict | None = None, **kwargs):
    """Random Forest -- decorrelated ensemble."""
    defaults = dict(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=10,
        max_features="sqrt",
        class_weight="balanced",
        random_state=44,
        n_jobs=1,
    )
    if tuned_params:
        defaults.update(tuned_params)
    defaults.update(kwargs)
    return RandomForestClassifier(**defaults)


def _build_lgbm(tuned_params: dict | None = None, **kwargs):
    """LightGBM classifier — strong on tabular data, fast."""
    try:
        from lightgbm import LGBMClassifier
        defaults = dict(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.7,
            min_child_samples=20,
            reg_alpha=0.1,
            reg_lambda=1.0,
            verbose=-1,
            random_state=45,
            n_jobs=1,
        )
        if tuned_params:
            defaults.update(tuned_params)
        defaults.update(kwargs)
        return LGBMClassifier(**defaults)
    except ImportError:
        return _build_gbm(tuned_params, **kwargs)  # fallback to sklearn GBM


def _build_ridge(**kwargs):
    """Ridge classifier — fast linear baseline."""
    defaults = dict(alpha=1.0)
    defaults.update(kwargs)
    return RidgeClassifier(**defaults)


def _build_mlp(input_dim: int, **kwargs):
    """PyTorch MLP for tabular data."""
    import torch
    import torch.nn as nn

    class StockMLP(nn.Module):
        def __init__(self, in_features: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_features, 128),
                nn.BatchNorm1d(128),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(128, 64),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
            )

        def forward(self, x):
            return self.net(x)

    return StockMLP(input_dim)


# ══════════════════════════════════════════════════════════════════════
#  PYTORCH MLP WRAPPER (sklearn-compatible interface)
# ══════════════════════════════════════════════════════════════════════

class TorchMLPClassifier:
    """Wraps PyTorch MLP with sklearn-like fit/predict/predict_proba."""

    def __init__(self, input_dim: int, epochs: int = 80, lr: float = 1e-3,
                 batch_size: int = 128, patience: int = 10):
        import torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = _build_mlp(input_dim).to(self.device)
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.patience = patience
        self.input_dim = input_dim

    def fit(self, X: np.ndarray, y: np.ndarray,
            X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None):
        import torch
        import torch.nn as nn
        from torch.utils.data import TensorDataset, DataLoader

        self.model.train()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=5
        )
        criterion = nn.BCEWithLogitsLoss()

        X_t = torch.FloatTensor(X).to(self.device)
        y_t = torch.FloatTensor(y).unsqueeze(1).to(self.device)
        dataset = TensorDataset(X_t, y_t)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        best_loss = float("inf")
        patience_counter = 0
        best_state = None

        for epoch in range(self.epochs):
            self.model.train()
            epoch_loss = 0
            for xb, yb in loader:
                optimizer.zero_grad()
                out = self.model(xb)
                loss = criterion(out, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                epoch_loss += loss.item() * len(xb)
            epoch_loss /= len(X)

            # Validation
            if X_val is not None:
                self.model.eval()
                with torch.no_grad():
                    X_v = torch.FloatTensor(X_val).to(self.device)
                    y_v = torch.FloatTensor(y_val).unsqueeze(1).to(self.device)
                    val_out = self.model(X_v)
                    val_loss = criterion(val_out, y_v).item()
                scheduler.step(val_loss)

                if val_loss < best_loss:
                    best_loss = val_loss
                    patience_counter = 0
                    best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                else:
                    patience_counter += 1
                    if patience_counter >= self.patience:
                        break

        if best_state:
            self.model.load_state_dict(best_state)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        import torch
        self.model.eval()
        with torch.no_grad():
            X_t = torch.FloatTensor(X).to(self.device)
            logits = self.model(X_t).squeeze(1).cpu().numpy()
            prob_up = 1 / (1 + np.exp(-logits))
            return np.column_stack([1 - prob_up, prob_up])

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        return (proba[:, 1] >= 0.5).astype(int)


# ══════════════════════════════════════════════════════════════════════
#  WALK-FORWARD TRAINING WITH STACKING
# ══════════════════════════════════════════════════════════════════════

class ModelTrainer:
    """
    Trains multiple base models using walk-forward (expanding window)
    cross-validation, then trains a meta-learner on out-of-fold predictions.

    This avoids the two biggest accuracy killers:
      1. Scaler leakage (scaler fit only on training fold)
      2. Overfitting (validated on temporally later data)
    """

    def __init__(self, n_splits: int = 5, use_mlp: bool = True,
                 feature_selection_top_k: int = 60,
                 min_train_years: int = 2, expanding: bool = True,
                 embargo_days: int = 0,
                 tuned_params: Optional[Dict[str, Dict]] = None):
        self.n_splits = n_splits          # fallback if walk-forward unavailable
        self.use_mlp = use_mlp
        self.top_k = feature_selection_top_k
        self.min_train_years = min_train_years
        self.expanding = expanding
        self.embargo_days = embargo_days
        self.tuned_params = tuned_params or {}  # model_name -> params dict

        # State
        self.scaler: Optional[StandardScaler] = None
        self.selected_features: List[str] = []
        self.base_models: Dict[str, object] = {}
        self.meta_model: Optional[LogisticRegression] = None
        self.oof_metrics: Dict = {}

    def _get_base_models(self, input_dim: int) -> Dict:
        models = {
            "xgboost": _build_xgboost(tuned_params=self.tuned_params.get("xgboost")),
            "lgbm": _build_lgbm(tuned_params=self.tuned_params.get("lgbm")),
            "gbm": _build_gbm(),
            "rf": _build_rf(tuned_params=self.tuned_params.get("rf")),
            "ridge": _build_ridge(),
        }
        if self.use_mlp:
            models["mlp"] = TorchMLPClassifier(input_dim=input_dim, epochs=60)
        return models

    def train(self, df: pd.DataFrame, feature_cols: List[str],
              target_col: str = "Target") -> Dict:
        """
        Full training pipeline with year-based walk-forward validation:
          1. Feature selection (RF importance on earliest data)
          2. Year-based expanding-window CV for OOF predictions
          3. Train final base models on all data
          4. Train meta-learner on OOF predictions

        Returns dict with metrics and model info.
        """
        from pipeline.feature_engineering import FeatureEngine

        # Drop rows with NaN target
        df = df.dropna(subset=[target_col]).copy()

        X_all = df[feature_cols].copy()
        y_all = df[target_col].values.astype(int)

        logger.info(f"Training on {len(X_all)} samples, {len(feature_cols)} features")

        # ── Step 1: Feature selection on first 80% of data ───────────
        split_80 = int(len(X_all) * 0.8)
        X_sel = X_all.iloc[:split_80].fillna(0)
        y_sel = y_all[:split_80]

        self.selected_features = FeatureEngine.select_by_importance(
            X_sel, y_sel, top_k=self.top_k
        )
        X_all = X_all[self.selected_features]
        logger.info(f"Selected {len(self.selected_features)} features")

        # ── Step 2: Year-based walk-forward CV ───────────────────────
        wfv = WalkForwardValidator(
            min_train_years=self.min_train_years,
            expanding=self.expanding,
            embargo_days=self.embargo_days,
        )
        folds = wfv.split(df)
        logger.info(wfv.summary(folds))

        n_models = 6 if self.use_mlp else 5  # xgb, lgbm, gbm, rf, ridge (+mlp)
        oof_preds = np.zeros((len(X_all), n_models))
        oof_mask = np.zeros(len(X_all), dtype=bool)

        fold_metrics = []

        for train_idx, val_idx, fold_info in folds:
            fold_num = fold_info["fold_num"]
            train_yrs = fold_info.get("train_years", [])
            test_yr = fold_info.get("test_year", "?")
            logger.info(
                f"Fold {fold_num}: Train {train_yrs} ({len(train_idx)} rows) "
                f"→ Test {test_yr} ({len(val_idx)} rows)"
            )

            X_tr = X_all.iloc[train_idx].values
            y_tr = y_all[train_idx]
            X_val = X_all.iloc[val_idx].values
            y_val = y_all[val_idx]

            # Fit scaler on training fold ONLY (no data leakage)
            scaler = StandardScaler()
            X_tr_scaled = scaler.fit_transform(np.nan_to_num(X_tr, 0))
            X_val_scaled = scaler.transform(np.nan_to_num(X_val, 0))

            fold_models = self._get_base_models(len(self.selected_features))

            for i, (name, model) in enumerate(fold_models.items()):
                if name == "mlp":
                    model.fit(X_tr_scaled, y_tr, X_val_scaled, y_val)
                    proba = model.predict_proba(X_val_scaled)[:, 1]
                elif name == "ridge":
                    model.fit(X_tr_scaled, y_tr)
                    # RidgeClassifier decision function as proxy
                    dec = model.decision_function(X_val_scaled)
                    proba = 1 / (1 + np.exp(-dec))
                elif name == "xgboost":
                    model.fit(
                        X_tr_scaled, y_tr,
                        eval_set=[(X_val_scaled, y_val)],
                        verbose=False,
                    )
                    proba = model.predict_proba(X_val_scaled)[:, 1]
                elif name == "lgbm":
                    model.fit(X_tr_scaled, y_tr)
                    proba = model.predict_proba(X_val_scaled)[:, 1]
                else:
                    model.fit(X_tr_scaled, y_tr)
                    proba = model.predict_proba(X_val_scaled)[:, 1]

                oof_preds[val_idx, i] = proba

            oof_mask[val_idx] = True

            # Fold accuracy
            fold_ensemble = oof_preds[val_idx].mean(axis=1)
            fold_acc = np.mean((fold_ensemble >= 0.5).astype(int) == y_val)
            fold_metrics.append({
                "fold": fold_num,
                "train_years": train_yrs,
                "test_year": test_yr,
                "accuracy": round(fold_acc, 4),
                "samples": len(val_idx),
                "train_start": fold_info["train_start"],
                "train_end": fold_info["train_end"],
                "test_start": fold_info["test_start"],
                "test_end": fold_info["test_end"],
            })
            logger.info(
                f"  Fold {fold_num} (Test {test_yr}) ensemble accuracy: "
                f"{fold_acc:.4f}"
            )

        # ── Step 3: Train meta-learner on OOF predictions ────────────
        oof_X = oof_preds[oof_mask]
        oof_y = y_all[oof_mask]

        # Use CalibratedClassifierCV for well-calibrated probabilities
        # This ensures model outputs ~0.60 actually means 60% chance of UP
        from sklearn.calibration import CalibratedClassifierCV
        base_meta = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
        base_meta.fit(oof_X, oof_y)
        # Calibrate on OOF predictions using isotonic regression for flexibility
        self.meta_model = CalibratedClassifierCV(base_meta, method="isotonic", cv=3)
        self.meta_model.fit(oof_X, oof_y)

        # Meta-learner OOF accuracy
        meta_pred = self.meta_model.predict(oof_X)
        meta_acc = np.mean(meta_pred == oof_y)
        logger.info(f"Meta-learner OOF accuracy: {meta_acc:.4f}")

        # ── Step 4: Retrain final base models on ALL data ────────────
        self.scaler = StandardScaler()
        X_full = self.scaler.fit_transform(np.nan_to_num(X_all.values, 0))
        y_full = y_all

        self.base_models = self._get_base_models(len(self.selected_features))
        for name, model in self.base_models.items():
            if name == "mlp":
                # Use last 20% as val for early stopping
                split = int(len(X_full) * 0.8)
                model.fit(X_full[:split], y_full[:split],
                          X_full[split:], y_full[split:])
            elif name == "xgboost":
                split = int(len(X_full) * 0.85)
                model.fit(
                    X_full[:split], y_full[:split],
                    eval_set=[(X_full[split:], y_full[split:])],
                    verbose=False,
                )
            elif name == "lgbm":
                model.fit(X_full, y_full)
            else:
                model.fit(X_full, y_full)
            logger.info(f"  Final {name} trained")

        # ── Compile metrics ──────────────────────────────────────────
        self.oof_metrics = {
            "meta_oof_accuracy": round(meta_acc, 4),
            "fold_metrics": fold_metrics,
            "n_features": len(self.selected_features),
            "n_samples": len(X_all),
            "n_folds": len(folds),
            "validation_type": "walk_forward_yearly",
            "expanding": self.expanding,
            "min_train_years": self.min_train_years,
            "tuned_params": {k: str(v)[:200] for k, v in self.tuned_params.items()} if self.tuned_params else None,
            "timestamp": datetime.now().isoformat(),
        }

        return self.oof_metrics

    # ── Prediction ───────────────────────────────────────────────────

    def predict(self, X: pd.DataFrame) -> Dict:
        """
        Predict on new data using trained pipeline.
        Returns dict with probability, prediction, and per-model probabilities.
        """
        if not self.base_models or self.scaler is None or self.meta_model is None:
            return {"error": "Model not trained yet"}

        X_feat = X[self.selected_features].copy()
        X_scaled = self.scaler.transform(np.nan_to_num(X_feat.values, 0))

        base_probs = []
        model_probs = {}

        for name, model in self.base_models.items():
            if name == "ridge":
                dec = model.decision_function(X_scaled)
                proba = 1 / (1 + np.exp(-dec))
            elif name == "mlp":
                proba = model.predict_proba(X_scaled)[:, 1]
            elif name == "lgbm":
                proba = model.predict_proba(X_scaled)[:, 1]
            else:
                proba = model.predict_proba(X_scaled)[:, 1]

            base_probs.append(proba)
            model_probs[name] = proba

        # Stack for meta-learner
        stacked = np.column_stack(base_probs)
        meta_proba = self.meta_model.predict_proba(stacked)[:, 1]
        meta_pred = (meta_proba >= 0.5).astype(int)

        return {
            "probability": meta_proba,
            "prediction": meta_pred,
            "model_probabilities": model_probs,
            "direction": ["UP" if p == 1 else "DOWN" for p in meta_pred],
        }

    # ── Persistence ──────────────────────────────────────────────────

    def save(self, ticker: str):
        """Save all model artifacts for a ticker."""
        tag = ticker.replace(".", "_")
        path = MODEL_DIR / f"pipeline_{tag}.pkl"
        state = {
            "scaler": self.scaler,
            "selected_features": self.selected_features,
            "base_models": {},
            "meta_model": self.meta_model,
            "oof_metrics": self.oof_metrics,
            "timestamp": datetime.now().isoformat(),
        }

        # Save sklearn models directly, PyTorch model separately
        for name, model in self.base_models.items():
            if name == "mlp":
                import torch
                mlp_path = MODEL_DIR / f"mlp_{tag}.pt"
                torch.save(model.model.state_dict(), mlp_path)
                state["base_models"][name] = {
                    "type": "torch_mlp",
                    "input_dim": model.input_dim,
                    "path": str(mlp_path),
                }
            else:
                state["base_models"][name] = model

        with open(path, "wb") as f:
            pickle.dump(state, f)
        logger.info(f"Model saved to {path}")

    def load(self, ticker: str) -> bool:
        """Load saved model artifacts. Returns True if successful."""
        tag = ticker.replace(".", "_")
        path = MODEL_DIR / f"pipeline_{tag}.pkl"
        if not path.exists():
            return False

        try:
            with open(path, "rb") as f:
                state = pickle.load(f)

            self.scaler = state["scaler"]
            self.selected_features = state["selected_features"]
            self.meta_model = state["meta_model"]
            self.oof_metrics = state.get("oof_metrics", {})

            self.base_models = {}
            for name, obj in state["base_models"].items():
                if isinstance(obj, dict) and obj.get("type") == "torch_mlp":
                    import torch
                    mlp = TorchMLPClassifier(input_dim=obj["input_dim"])
                    mlp.model.load_state_dict(torch.load(obj["path"], weights_only=True))
                    self.base_models[name] = mlp
                else:
                    self.base_models[name] = obj

            logger.info(f"Model loaded from {path}")
            return True
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return False
