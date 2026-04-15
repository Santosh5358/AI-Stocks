"""
pipeline/ensemble_model.py
===========================
Weighted ensemble combining:
    • XGBoost          (weight 0.40)
    • LSTM             (weight 0.30)   – PyTorch time-series model
    • RandomForest     (weight 0.30)

Also trains a GradientBoosting model and reports its metrics, but the final
prediction uses only the three above via weighted averaging.

Walk-forward TimeSeriesSplit cross-validation selects the best weight
combination per CV iteration and the overall best ensemble is persisted.
"""

from __future__ import annotations

import logging
import pickle
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from pipeline.walk_forward import WalkForwardValidator

logger = logging.getLogger(__name__)

MODEL_DIR = Path(__file__).resolve().parent.parent / "saved_models_v3"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────
# Ensemble weights (user-specified)
# ─────────────────────────────────────────────────────────────────────
DEFAULT_WEIGHTS = {"xgboost": 0.40, "lstm": 0.30, "rf": 0.30}


# ══════════════════════════════════════════════════════════════════════
#  SKLEARN BASE MODELS
# ══════════════════════════════════════════════════════════════════════

def build_xgboost(tuned_params: dict | None = None, **kw):
    from xgboost import XGBClassifier

    defaults = dict(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.08,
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
    defaults.update(kw)
    return XGBClassifier(**defaults)


def build_gbm(tuned_params: dict | None = None, **kw):
    defaults = dict(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.08,
        subsample=0.8,
        min_samples_leaf=20,
        max_features=0.7,
        random_state=43,
    )
    if tuned_params:
        defaults.update(tuned_params)
    defaults.update(kw)
    return GradientBoostingClassifier(**defaults)


def build_rf(tuned_params: dict | None = None, **kw):
    defaults = dict(
        n_estimators=100,
        max_depth=8,
        min_samples_leaf=10,
        max_features="sqrt",
        class_weight="balanced",
        random_state=44,
        n_jobs=1,
    )
    if tuned_params:
        defaults.update(tuned_params)
    defaults.update(kw)
    return RandomForestClassifier(**defaults)


# ══════════════════════════════════════════════════════════════════════
#  LSTM MODEL (PyTorch, sklearn-compatible wrapper)
# ══════════════════════════════════════════════════════════════════════

class _LSTMNet:
    """Raw PyTorch LSTM network for binary classification."""

    def __init__(self, input_dim: int, hidden_dim: int = 64,
                 num_layers: int = 2, dropout: float = 0.3):
        import torch
        import torch.nn as nn

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        class _Net(nn.Module):
            def __init__(self_inner):
                super().__init__()
                self_inner.lstm = nn.LSTM(
                    input_size=input_dim,
                    hidden_size=hidden_dim,
                    num_layers=num_layers,
                    batch_first=True,
                    dropout=dropout if num_layers > 1 else 0,
                )
                self_inner.bn = nn.BatchNorm1d(hidden_dim)
                self_inner.dropout = nn.Dropout(dropout)
                self_inner.fc = nn.Linear(hidden_dim, 1)

            def forward(self_inner, x):
                # x: (batch, seq_len, features)
                lstm_out, _ = self_inner.lstm(x)
                last = lstm_out[:, -1, :]          # last timestep
                last = self_inner.bn(last)
                last = self_inner.dropout(last)
                return self_inner.fc(last).squeeze(-1)

        self.model = _Net().to(self.device)
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers


class LSTMClassifier:
    """
    Sklearn-compatible wrapper around a PyTorch LSTM.

    Converts flat feature vectors into sequences using a sliding window
    (seq_len consecutive rows).  Training uses BCE loss with early stopping.
    """

    def __init__(self, input_dim: int, seq_len: int = 10,
                 hidden_dim: int = 64, num_layers: int = 2,
                 dropout: float = 0.3, lr: float = 1e-3,
                 epochs: int = 20, batch_size: int = 64,
                 patience: int = 5):
        import torch

        self.seq_len = seq_len
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout_ = dropout
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self._net = _LSTMNet(input_dim, hidden_dim, num_layers, dropout)
        self.model = self._net.model

    # ── helpers: flat → sequences ────────────────────────────────────

    @staticmethod
    def _make_sequences(X: np.ndarray, y: np.ndarray, seq_len: int):
        """Create (N-seq_len+1, seq_len, F) tensor from (N, F) matrix."""
        seqs, labels = [], []
        for i in range(seq_len - 1, len(X)):
            seqs.append(X[i - seq_len + 1: i + 1])
            labels.append(y[i])
        return np.array(seqs, dtype=np.float32), np.array(labels, dtype=np.float32)

    # ── fit ──────────────────────────────────────────────────────────

    def fit(self, X: np.ndarray, y: np.ndarray,
            X_val: Optional[np.ndarray] = None,
            y_val: Optional[np.ndarray] = None):
        import torch
        import torch.nn as nn
        from torch.utils.data import TensorDataset, DataLoader

        X_seq, y_seq = self._make_sequences(X, y, self.seq_len)
        if len(X_seq) < 10:
            logger.warning("LSTM: too few sequences, skipping training")
            return self

        X_t = torch.FloatTensor(X_seq).to(self.device)
        y_t = torch.FloatTensor(y_seq).to(self.device)
        ds = TensorDataset(X_t, y_t)
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True)

        # Validation sequences
        has_val = X_val is not None and len(X_val) >= self.seq_len
        if has_val:
            Xv_seq, yv_seq = self._make_sequences(X_val, y_val, self.seq_len)
            Xv_t = torch.FloatTensor(Xv_seq).to(self.device)
            yv_t = torch.FloatTensor(yv_seq).to(self.device)

        self.model.train()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr,
                                       weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=4)
        criterion = nn.BCEWithLogitsLoss()

        best_loss = float("inf")
        no_improve = 0
        best_state = None

        for epoch in range(self.epochs):
            self.model.train()
            total_loss = 0
            for xb, yb in loader:
                optimizer.zero_grad()
                logits = self.model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item() * len(xb)

            if has_val:
                self.model.eval()
                with torch.no_grad():
                    v_logits = self.model(Xv_t)
                    v_loss = criterion(v_logits, yv_t).item()
                scheduler.step(v_loss)

                if v_loss < best_loss:
                    best_loss = v_loss
                    no_improve = 0
                    best_state = {k: v.cpu().clone()
                                  for k, v in self.model.state_dict().items()}
                else:
                    no_improve += 1
                    if no_improve >= self.patience:
                        break

        if best_state:
            self.model.load_state_dict(best_state)
        return self

    # ── predict ──────────────────────────────────────────────────────

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return (N_valid, 2) probability array.  N_valid = N - seq_len + 1."""
        import torch

        X_seq, _ = self._make_sequences(X, np.zeros(len(X)), self.seq_len)
        self.model.eval()
        with torch.no_grad():
            X_t = torch.FloatTensor(X_seq).to(self.device)
            logits = self.model(X_t).cpu().numpy()
            p1 = 1 / (1 + np.exp(-logits))
            return np.column_stack([1 - p1, p1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def predict_proba_flat(self, X: np.ndarray) -> np.ndarray:
        """
        Return proba array with the SAME length as X by padding the first
        (seq_len-1) positions with 0.5 (neutral).
        """
        if len(X) < self.seq_len:
            return np.full(len(X), 0.5)
        raw = self.predict_proba(X)[:, 1]       # length = len(X) - seq_len + 1
        pad = np.full(self.seq_len - 1, 0.5)
        return np.concatenate([pad, raw])


# ══════════════════════════════════════════════════════════════════════
#  ENSEMBLE TRAINER
# ══════════════════════════════════════════════════════════════════════

class EnsembleTrainer:
    """
    Trains XGBoost, RandomForest, GradientBoosting, and LSTM, then combines
    predictions with:
        final = 0.40 * xgboost + 0.30 * lstm + 0.30 * random_forest

    Training uses walk-forward TimeSeriesSplit cross-validation.
    The best-performing fold combination is saved as the production model.
    """

    def __init__(self, n_splits: int = 3, seq_len: int = 10,
                 feature_top_k: int = 40,
                 weights: Optional[Dict[str, float]] = None,
                 min_train_years: int = 2, expanding: bool = True,
                 embargo_days: int = 0,
                 tuned_params: Optional[Dict[str, Dict]] = None):
        self.n_splits = n_splits          # fallback if walk-forward unavailable
        self.seq_len = seq_len
        self.top_k = feature_top_k
        self.weights = weights or DEFAULT_WEIGHTS.copy()
        self.min_train_years = min_train_years
        self.expanding = expanding
        self.embargo_days = embargo_days
        self.tuned_params = tuned_params or {}  # model_name -> params dict

        # Trained state
        self.scaler: Optional[StandardScaler] = None
        self.selected_features: List[str] = []
        self.models: Dict[str, object] = {}
        self.training_metrics: Dict = {}

    # ── internal helpers ─────────────────────────────────────────────

    def _build_all_models(self, input_dim: int) -> Dict[str, object]:
        xgb_tp = self.tuned_params.get("xgboost")
        rf_tp = self.tuned_params.get("rf")
        lstm_tp = self.tuned_params.get("lstm")

        # LSTM: apply tuned architecture if available
        lstm_kw = dict(input_dim=input_dim, seq_len=self.seq_len)
        if lstm_tp:
            lstm_kw.update({
                k: lstm_tp[k] for k in
                ("hidden_dim", "num_layers", "dropout", "lr",
                 "seq_len", "batch_size", "epochs")
                if k in lstm_tp
            })
            if "seq_len" in lstm_tp:
                self.seq_len = lstm_tp["seq_len"]  # keep in sync
                lstm_kw["seq_len"] = lstm_tp["seq_len"]

        return {
            "xgboost": build_xgboost(tuned_params=xgb_tp),
            "gbm": build_gbm(),
            "rf": build_rf(tuned_params=rf_tp),
            "lstm": LSTMClassifier(**lstm_kw),
        }

    @staticmethod
    def _get_proba(model, X_scaled, name, seq_len):
        """Get P(UP) array (same length as X_scaled) from a trained model."""
        if name == "lstm":
            return model.predict_proba_flat(X_scaled)
        else:
            return model.predict_proba(X_scaled)[:, 1]

    def _weighted_ensemble(self, probs: Dict[str, np.ndarray]) -> np.ndarray:
        """Combine model probabilities using user-specified weights."""
        result = np.zeros_like(next(iter(probs.values())))
        total_w = 0.0
        for name, w in self.weights.items():
            if name in probs:
                result += w * probs[name]
                total_w += w
        if total_w > 0:
            result /= total_w      # normalise in case not all models present
        return result

    # ── TRAIN ────────────────────────────────────────────────────────

    def train(self, df: pd.DataFrame, feature_cols: List[str],
              target_col: str = "Target") -> Dict:
        """
        Full training pipeline with year-based walk-forward validation:
            1. Feature selection (RF importance)
            2. Year-based expanding-window CV
            3. Retrain final models on all data
            4. Report per-fold and per-model metrics

        Returns dict with all metrics.
        """
        from pipeline.feature_engineering import FeatureEngine

        df = df.dropna(subset=[target_col]).copy()
        X_all = df[feature_cols].copy()
        y_all = df[target_col].values.astype(int)

        logger.info(f"Ensemble training: {len(X_all)} samples, "
                     f"{len(feature_cols)} features")

        # ── 1. Feature selection (first 80 %) ────────────────────────
        split_80 = int(len(X_all) * 0.8)
        X_sel = X_all.iloc[:split_80].fillna(0)
        y_sel = y_all[:split_80]
        self.selected_features = FeatureEngine.select_by_importance(
            X_sel, y_sel, top_k=self.top_k,
        )
        X_all = X_all[self.selected_features]
        n_feat = len(self.selected_features)
        logger.info(f"Selected {n_feat} features")

        # ── 2. Year-based walk-forward CV ────────────────────────────
        wfv = WalkForwardValidator(
            min_train_years=self.min_train_years,
            expanding=self.expanding,
            embargo_days=self.embargo_days,
        )
        folds = wfv.split(df)
        logger.info(wfv.summary(folds))

        fold_results = []
        oof_ensemble = np.full(len(X_all), np.nan)
        oof_true = y_all.copy()

        best_fold_acc = 0.0
        best_fold_idx = -1

        for tr_idx, val_idx, fold_info in folds:
            fold_i = fold_info["fold_num"]
            train_yrs = fold_info.get("train_years", [])
            test_yr = fold_info.get("test_year", "?")
            logger.info(
                f"Fold {fold_i}: Train {train_yrs} ({len(tr_idx)} rows) "
                f"→ Test {test_yr} ({len(val_idx)} rows)"
            )

            X_tr = X_all.iloc[tr_idx].values
            y_tr = y_all[tr_idx]
            X_val = X_all.iloc[val_idx].values
            y_val = y_all[val_idx]

            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(np.nan_to_num(X_tr, 0))
            X_val_s = scaler.transform(np.nan_to_num(X_val, 0))

            fold_models = self._build_all_models(n_feat)
            fold_probs: Dict[str, np.ndarray] = {}

            for name, model in fold_models.items():
                import time as _time
                _t0 = _time.time()
                if name == "lstm":
                    val_start = max(0, len(X_tr_s) - self.seq_len + 1)
                    X_lstm_val_ctx = np.vstack([X_tr_s[val_start:], X_val_s])
                    y_lstm_val_ctx = np.concatenate([y_tr[val_start:], y_val])
                    model.fit(X_tr_s, y_tr, X_val_s, y_val)
                    full_p = model.predict_proba_flat(X_lstm_val_ctx)
                    # take only the val portion
                    fold_probs[name] = full_p[len(X_tr_s[val_start:]):]
                elif name == "xgboost":
                    model.fit(X_tr_s, y_tr,
                              eval_set=[(X_val_s, y_val)], verbose=False)
                    fold_probs[name] = model.predict_proba(X_val_s)[:, 1]
                else:
                    model.fit(X_tr_s, y_tr)
                    fold_probs[name] = model.predict_proba(X_val_s)[:, 1]
                logger.info(f"    {name}: {_time.time()-_t0:.1f}s")

            # Weighted ensemble on validation
            ens_prob = self._weighted_ensemble(fold_probs)
            ens_pred = (ens_prob >= 0.5).astype(int)

            acc = accuracy_score(y_val, ens_pred)
            f1 = f1_score(y_val, ens_pred, zero_division=0)

            try:
                auc = roc_auc_score(y_val, ens_prob)
            except Exception:
                auc = None

            per_model_acc = {}
            for mn, mp in fold_probs.items():
                per_model_acc[mn] = round(accuracy_score(
                    y_val, (mp >= 0.5).astype(int)), 4)

            fold_results.append({
                "fold": fold_i,
                "train_years": train_yrs,
                "test_year": test_yr,
                "accuracy": round(acc, 4),
                "f1": round(f1, 4),
                "auc": round(auc, 4) if auc else None,
                "per_model": per_model_acc,
                "samples": len(val_idx),
                "train_start": fold_info["train_start"],
                "train_end": fold_info["train_end"],
                "test_start": fold_info["test_start"],
                "test_end": fold_info["test_end"],
            })
            oof_ensemble[val_idx] = ens_prob

            if acc > best_fold_acc:
                best_fold_acc = acc
                best_fold_idx = fold_i

            logger.info(
                f"  Fold {fold_i} (Test {test_yr}) ensemble acc={acc:.4f}  "
                f"f1={f1:.4f}  per-model={per_model_acc}"
            )

        # Overall OOF accuracy (only where we have predictions)
        valid = ~np.isnan(oof_ensemble)
        if valid.sum() > 0:
            oof_acc = accuracy_score(
                y_all[valid], (oof_ensemble[valid] >= 0.5).astype(int))
        else:
            oof_acc = 0

        logger.info(f"OOF ensemble accuracy: {oof_acc:.4f}")

        # ── 3. Retrain final models on ALL data ──────────────────────
        import time as _time
        self.scaler = StandardScaler()
        X_full = self.scaler.fit_transform(np.nan_to_num(X_all.values, 0))
        y_full = y_all

        self.models = self._build_all_models(n_feat)
        for name, model in self.models.items():
            _t0 = _time.time()
            if name == "lstm":
                split = int(len(X_full) * 0.8)
                model.fit(X_full[:split], y_full[:split],
                          X_full[split:], y_full[split:])
            elif name == "xgboost":
                split = int(len(X_full) * 0.85)
                model.fit(X_full[:split], y_full[:split],
                          eval_set=[(X_full[split:], y_full[split:])],
                          verbose=False)
            else:
                model.fit(X_full, y_full)
            logger.info(f"  Final {name} trained on {len(X_full)} samples ({_time.time()-_t0:.1f}s)")

        # ── 4. compile metrics ───────────────────────────────────────
        self.training_metrics = {
            "oof_accuracy": round(oof_acc, 4),
            "best_fold_accuracy": round(best_fold_acc, 4),
            "best_fold_idx": best_fold_idx,
            "fold_results": fold_results,
            "weights": self.weights,
            "n_features": n_feat,
            "n_samples": len(X_all),
            "n_folds": len(folds),
            "validation_type": "walk_forward_yearly",
            "expanding": self.expanding,
            "min_train_years": self.min_train_years,
            "seq_len": self.seq_len,
            "tuned_params": {k: str(v)[:200] for k, v in self.tuned_params.items()} if self.tuned_params else None,
            "timestamp": datetime.now().isoformat(),
        }
        return self.training_metrics

    # ── PREDICT ──────────────────────────────────────────────────────

    def predict(self, X: pd.DataFrame) -> Dict:
        """
        Predict on new data.  Returns:
            probability    – weighted ensemble P(UP) per row
            prediction     – 0/1 per row
            direction      – "UP"/"DOWN" per row
            model_probs    – per-model P(UP) dict
        """
        if not self.models or self.scaler is None:
            return {"error": "Model not trained"}

        X_feat = X[self.selected_features].copy()
        X_s = self.scaler.transform(np.nan_to_num(X_feat.values, 0))

        probs: Dict[str, np.ndarray] = {}
        for name, model in self.models.items():
            probs[name] = self._get_proba(model, X_s, name, self.seq_len)

        ens = self._weighted_ensemble(probs)
        preds = (ens >= 0.5).astype(int)

        return {
            "probability": ens,
            "prediction": preds,
            "direction": ["UP" if p == 1 else "DOWN" for p in preds],
            "model_probabilities": probs,
        }

    # ── PERSISTENCE ──────────────────────────────────────────────────

    def save(self, ticker: str):
        import torch

        tag = ticker.replace(".", "_")
        path = MODEL_DIR / f"ensemble_{tag}.pkl"

        state = {
            "scaler": self.scaler,
            "selected_features": self.selected_features,
            "weights": self.weights,
            "training_metrics": self.training_metrics,
            "seq_len": self.seq_len,
            "timestamp": datetime.now().isoformat(),
            "models": {},
        }

        for name, model in self.models.items():
            if name == "lstm":
                lstm_path = MODEL_DIR / f"lstm_{tag}.pt"
                torch.save(model.model.state_dict(), lstm_path)
                state["models"][name] = {
                    "type": "lstm",
                    "input_dim": model.input_dim,
                    "hidden_dim": model.hidden_dim,
                    "num_layers": model.num_layers,
                    "seq_len": model.seq_len,
                    "path": str(lstm_path),
                }
            else:
                state["models"][name] = model

        with open(path, "wb") as f:
            pickle.dump(state, f)
        logger.info(f"Ensemble saved → {path}")

    def load(self, ticker: str) -> bool:
        import torch

        tag = ticker.replace(".", "_")
        path = MODEL_DIR / f"ensemble_{tag}.pkl"
        if not path.exists():
            return False

        try:
            with open(path, "rb") as f:
                state = pickle.load(f)

            self.scaler = state["scaler"]
            self.selected_features = state["selected_features"]
            self.weights = state["weights"]
            self.training_metrics = state.get("training_metrics", {})
            self.seq_len = state.get("seq_len", 10)

            self.models = {}
            for name, obj in state["models"].items():
                if isinstance(obj, dict) and obj.get("type") == "lstm":
                    lstm = LSTMClassifier(
                        input_dim=obj["input_dim"],
                        hidden_dim=obj["hidden_dim"],
                        num_layers=obj["num_layers"],
                        seq_len=obj["seq_len"],
                    )
                    lstm.model.load_state_dict(
                        torch.load(obj["path"], weights_only=True))
                    self.models[name] = lstm
                else:
                    self.models[name] = obj

            logger.info(f"Ensemble loaded ← {path}")
            return True
        except Exception as e:
            logger.error(f"Load failed: {e}")
            return False
