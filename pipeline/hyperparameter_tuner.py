"""
pipeline/hyperparameter_tuner.py
=================================
Automated hyperparameter optimization using Optuna.

Tunes:
    - XGBoost parameters
    - RandomForest parameters
    - LSTM architecture (hidden_dim, num_layers, dropout, lr, seq_len)

Multi-objective optimization targeting:
    1. Highest prediction accuracy
    2. Highest F1 score
    3. Lowest overfitting (smallest train-val accuracy gap)

Uses walk-forward year-based CV for evaluation to prevent data leakage.
"""

from __future__ import annotations

import logging
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

import optuna
from optuna.samplers import TPESampler

logger = logging.getLogger(__name__)

# Suppress Optuna's noisy trial-level logs
optuna.logging.set_verbosity(optuna.logging.WARNING)


# ======================================================================
#  SEARCH SPACES
# ======================================================================

def _xgboost_params(trial: optuna.Trial) -> Dict[str, Any]:
    """Suggest XGBoost hyperparameters."""
    return {
        "n_estimators": trial.suggest_int("xgb_n_estimators", 50, 500, step=50),
        "max_depth": trial.suggest_int("xgb_max_depth", 2, 8),
        "learning_rate": trial.suggest_float("xgb_learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("xgb_subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("xgb_colsample_bytree", 0.4, 1.0),
        "min_child_weight": trial.suggest_int("xgb_min_child_weight", 1, 30),
        "gamma": trial.suggest_float("xgb_gamma", 0.0, 1.0),
        "reg_alpha": trial.suggest_float("xgb_reg_alpha", 1e-3, 10.0, log=True),
        "reg_lambda": trial.suggest_float("xgb_reg_lambda", 1e-3, 10.0, log=True),
        "scale_pos_weight": trial.suggest_float("xgb_scale_pos_weight", 0.5, 2.0),
        "eval_metric": "logloss",
        "early_stopping_rounds": 15,
        "random_state": 42,
        "n_jobs": 1,
    }


def _rf_params(trial: optuna.Trial) -> Dict[str, Any]:
    """Suggest RandomForest hyperparameters."""
    return {
        "n_estimators": trial.suggest_int("rf_n_estimators", 50, 500, step=50),
        "max_depth": trial.suggest_int("rf_max_depth", 3, 15),
        "min_samples_leaf": trial.suggest_int("rf_min_samples_leaf", 2, 50),
        "min_samples_split": trial.suggest_int("rf_min_samples_split", 2, 30),
        "max_features": trial.suggest_categorical(
            "rf_max_features", ["sqrt", "log2", 0.3, 0.5, 0.7]
        ),
        "class_weight": trial.suggest_categorical(
            "rf_class_weight", ["balanced", "balanced_subsample", None]
        ),
        "random_state": 44,
        "n_jobs": 1,
    }


def _lstm_params(trial: optuna.Trial) -> Dict[str, Any]:
    """Suggest LSTM architecture and training hyperparameters."""
    return {
        "hidden_dim": trial.suggest_categorical("lstm_hidden_dim", [32, 64, 128, 256]),
        "num_layers": trial.suggest_int("lstm_num_layers", 1, 3),
        "dropout": trial.suggest_float("lstm_dropout", 0.1, 0.5),
        "lr": trial.suggest_float("lstm_lr", 1e-4, 1e-2, log=True),
        "seq_len": trial.suggest_int("lstm_seq_len", 5, 30, step=5),
        "batch_size": trial.suggest_categorical("lstm_batch_size", [32, 64, 128]),
        "epochs": trial.suggest_int("lstm_epochs", 10, 40, step=5),
    }


# ======================================================================
#  MODEL BUILDERS (with custom params)
# ======================================================================

def _build_xgb_with_params(params: Dict) -> Any:
    from xgboost import XGBClassifier
    return XGBClassifier(**params)


def _build_rf_with_params(params: Dict) -> Any:
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(**params)


def _build_lstm_with_params(input_dim: int, params: Dict) -> Any:
    from pipeline.ensemble_model import LSTMClassifier
    return LSTMClassifier(
        input_dim=input_dim,
        seq_len=params["seq_len"],
        hidden_dim=params["hidden_dim"],
        num_layers=params["num_layers"],
        dropout=params["dropout"],
        lr=params["lr"],
        epochs=params["epochs"],
        batch_size=params["batch_size"],
    )


# ======================================================================
#  EVALUATION HELPERS
# ======================================================================

def _evaluate_model_on_fold(
    model: Any,
    model_name: str,
    X_tr_s: np.ndarray,
    y_tr: np.ndarray,
    X_val_s: np.ndarray,
    y_val: np.ndarray,
    lstm_params: Optional[Dict] = None,
) -> Tuple[float, float, float]:
    """
    Train and evaluate a model on one fold.

    Returns (val_accuracy, val_f1, overfit_gap).
    overfit_gap = train_accuracy - val_accuracy (lower is better).
    """
    try:
        if model_name == "xgboost":
            model.fit(X_tr_s, y_tr,
                      eval_set=[(X_val_s, y_val)], verbose=False)
            y_pred_val = model.predict(X_val_s)
            y_pred_tr = model.predict(X_tr_s)
        elif model_name == "lstm":
            model.fit(X_tr_s, y_tr, X_val_s, y_val)
            # For LSTM, get predictions on val
            seq_len = lstm_params.get("seq_len", 10) if lstm_params else 10
            val_start = max(0, len(X_tr_s) - seq_len + 1)
            X_lstm_ctx = np.vstack([X_tr_s[val_start:], X_val_s])
            full_p = model.predict_proba_flat(X_lstm_ctx)
            val_p = full_p[len(X_tr_s[val_start:]):]
            y_pred_val = (val_p >= 0.5).astype(int)

            # Train accuracy (approx, on last portion)
            tr_p = model.predict_proba_flat(X_tr_s)
            y_pred_tr = (tr_p >= 0.5).astype(int)
        else:
            # RandomForest and other sklearn models
            model.fit(X_tr_s, y_tr)
            y_pred_val = model.predict(X_val_s)
            y_pred_tr = model.predict(X_tr_s)

        val_acc = accuracy_score(y_val, y_pred_val)
        val_f1 = f1_score(y_val, y_pred_val, zero_division=0)
        tr_acc = accuracy_score(y_tr, y_pred_tr)

        overfit_gap = max(0.0, tr_acc - val_acc)
        return val_acc, val_f1, overfit_gap

    except Exception as e:
        logger.warning(f"Evaluation error for {model_name}: {e}")
        return 0.0, 0.0, 1.0  # worst-case


def _compute_composite_score(val_acc: float, val_f1: float,
                              overfit_gap: float) -> float:
    """
    Single composite score that balances all three objectives.

    Higher is better:
        score = 0.40 * accuracy + 0.40 * f1 - 0.20 * overfit_gap
    """
    return 0.40 * val_acc + 0.40 * val_f1 - 0.20 * overfit_gap


# ======================================================================
#  MAIN TUNER CLASS
# ======================================================================

class HyperparameterTuner:
    """
    Optuna-based hyperparameter optimizer for stock prediction models.

    Uses walk-forward year-based CV for evaluation. Optimizes a composite
    score of accuracy, F1, and overfitting gap.

    Parameters
    ----------
    n_trials : int
        Number of Optuna trials per model. Default 50.
    min_train_years : int
        Minimum training years for walk-forward splits. Default 2.
    max_folds : int
        Maximum number of CV folds to use for evaluation. Using fewer
        folds speeds up tuning. Default 3 (last 3 folds).
    random_state : int
        Random seed for reproducibility.
    """

    def __init__(self, n_trials: int = 50, min_train_years: int = 2,
                 max_folds: int = 3, random_state: int = 42):
        self.n_trials = n_trials
        self.min_train_years = min_train_years
        self.max_folds = max_folds
        self.random_state = random_state

        # Results: model_name -> best params dict
        self.best_params: Dict[str, Dict[str, Any]] = {}
        self.study_results: Dict[str, Dict[str, Any]] = {}

    def _prepare_folds(
        self, df: pd.DataFrame, feature_cols: List[str], target_col: str = "Target"
    ) -> Tuple[List, np.ndarray, np.ndarray, StandardScaler]:
        """Prepare walk-forward folds and data arrays."""
        from pipeline.walk_forward import WalkForwardValidator
        from pipeline.feature_engineering import FeatureEngine

        df = df.dropna(subset=[target_col]).copy()
        X_all = df[feature_cols].copy()
        y_all = df[target_col].values.astype(int)

        wfv = WalkForwardValidator(min_train_years=self.min_train_years)
        folds = wfv.split(df)

        if not folds:
            raise ValueError("No valid walk-forward folds for tuning")

        # Use only last max_folds for speed
        if len(folds) > self.max_folds:
            folds = folds[-self.max_folds:]

        return folds, X_all, y_all

    def _evaluate_across_folds(
        self,
        model_name: str,
        params: Dict,
        folds: List,
        X_all: pd.DataFrame,
        y_all: np.ndarray,
        input_dim: int,
    ) -> Tuple[float, float, float]:
        """
        Evaluate a parameter set across walk-forward folds.
        Returns mean (accuracy, f1, overfit_gap).
        """
        accs, f1s, gaps = [], [], []

        for tr_idx, val_idx, fold_info in folds:
            X_tr = X_all.iloc[tr_idx].values
            y_tr = y_all[tr_idx]
            X_val = X_all.iloc[val_idx].values
            y_val = y_all[val_idx]

            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(np.nan_to_num(X_tr, 0))
            X_val_s = scaler.transform(np.nan_to_num(X_val, 0))

            if model_name == "xgboost":
                model = _build_xgb_with_params(params)
            elif model_name == "rf":
                model = _build_rf_with_params(params)
            elif model_name == "lstm":
                model = _build_lstm_with_params(input_dim, params)
            else:
                raise ValueError(f"Unknown model: {model_name}")

            acc, f1, gap = _evaluate_model_on_fold(
                model, model_name, X_tr_s, y_tr, X_val_s, y_val,
                lstm_params=params if model_name == "lstm" else None,
            )
            accs.append(acc)
            f1s.append(f1)
            gaps.append(gap)

        return np.mean(accs), np.mean(f1s), np.mean(gaps)

    # ── Public tuning methods ─────────────────────────────────────────

    def tune_xgboost(
        self, df: pd.DataFrame, feature_cols: List[str],
        target_col: str = "Target",
    ) -> Dict[str, Any]:
        """Tune XGBoost hyperparameters. Returns best params dict."""
        logger.info(f"Tuning XGBoost ({self.n_trials} trials)...")
        folds, X_all, y_all = self._prepare_folds(df, feature_cols, target_col)
        input_dim = len(feature_cols)

        def objective(trial: optuna.Trial) -> float:
            params = _xgboost_params(trial)
            acc, f1, gap = self._evaluate_across_folds(
                "xgboost", params, folds, X_all, y_all, input_dim
            )
            # Store individual metrics as user attrs
            trial.set_user_attr("val_accuracy", round(acc, 4))
            trial.set_user_attr("val_f1", round(f1, 4))
            trial.set_user_attr("overfit_gap", round(gap, 4))
            return _compute_composite_score(acc, f1, gap)

        study = optuna.create_study(
            direction="maximize",
            sampler=TPESampler(seed=self.random_state),
            study_name="xgboost_tune",
        )
        study.optimize(objective, n_trials=self.n_trials, show_progress_bar=True)

        best = study.best_trial
        # Reconstruct the full params from best trial
        best_params = _xgboost_params(best)
        self.best_params["xgboost"] = best_params
        self.study_results["xgboost"] = {
            "best_score": round(best.value, 4),
            "best_accuracy": best.user_attrs.get("val_accuracy"),
            "best_f1": best.user_attrs.get("val_f1"),
            "best_overfit_gap": best.user_attrs.get("overfit_gap"),
            "n_trials": self.n_trials,
            "params": best_params,
        }

        logger.info(
            f"  XGBoost best: score={best.value:.4f}, "
            f"acc={best.user_attrs.get('val_accuracy')}, "
            f"f1={best.user_attrs.get('val_f1')}, "
            f"gap={best.user_attrs.get('overfit_gap')}"
        )
        return best_params

    def tune_rf(
        self, df: pd.DataFrame, feature_cols: List[str],
        target_col: str = "Target",
    ) -> Dict[str, Any]:
        """Tune RandomForest hyperparameters. Returns best params dict."""
        logger.info(f"Tuning RandomForest ({self.n_trials} trials)...")
        folds, X_all, y_all = self._prepare_folds(df, feature_cols, target_col)
        input_dim = len(feature_cols)

        def objective(trial: optuna.Trial) -> float:
            params = _rf_params(trial)
            acc, f1, gap = self._evaluate_across_folds(
                "rf", params, folds, X_all, y_all, input_dim
            )
            trial.set_user_attr("val_accuracy", round(acc, 4))
            trial.set_user_attr("val_f1", round(f1, 4))
            trial.set_user_attr("overfit_gap", round(gap, 4))
            return _compute_composite_score(acc, f1, gap)

        study = optuna.create_study(
            direction="maximize",
            sampler=TPESampler(seed=self.random_state),
            study_name="rf_tune",
        )
        study.optimize(objective, n_trials=self.n_trials, show_progress_bar=True)

        best = study.best_trial
        best_params = _rf_params(best)
        self.best_params["rf"] = best_params
        self.study_results["rf"] = {
            "best_score": round(best.value, 4),
            "best_accuracy": best.user_attrs.get("val_accuracy"),
            "best_f1": best.user_attrs.get("val_f1"),
            "best_overfit_gap": best.user_attrs.get("overfit_gap"),
            "n_trials": self.n_trials,
            "params": best_params,
        }

        logger.info(
            f"  RF best: score={best.value:.4f}, "
            f"acc={best.user_attrs.get('val_accuracy')}, "
            f"f1={best.user_attrs.get('val_f1')}, "
            f"gap={best.user_attrs.get('overfit_gap')}"
        )
        return best_params

    def tune_lstm(
        self, df: pd.DataFrame, feature_cols: List[str],
        target_col: str = "Target",
    ) -> Dict[str, Any]:
        """Tune LSTM architecture and training hyperparameters."""
        logger.info(f"Tuning LSTM ({self.n_trials} trials)...")
        folds, X_all, y_all = self._prepare_folds(df, feature_cols, target_col)
        input_dim = len(feature_cols)

        def objective(trial: optuna.Trial) -> float:
            params = _lstm_params(trial)
            acc, f1, gap = self._evaluate_across_folds(
                "lstm", params, folds, X_all, y_all, input_dim
            )
            trial.set_user_attr("val_accuracy", round(acc, 4))
            trial.set_user_attr("val_f1", round(f1, 4))
            trial.set_user_attr("overfit_gap", round(gap, 4))
            return _compute_composite_score(acc, f1, gap)

        study = optuna.create_study(
            direction="maximize",
            sampler=TPESampler(seed=self.random_state),
            study_name="lstm_tune",
        )
        # LSTM is slower, so optionally use fewer trials
        study.optimize(objective, n_trials=self.n_trials, show_progress_bar=True)

        best = study.best_trial
        best_params = _lstm_params(best)
        self.best_params["lstm"] = best_params
        self.study_results["lstm"] = {
            "best_score": round(best.value, 4),
            "best_accuracy": best.user_attrs.get("val_accuracy"),
            "best_f1": best.user_attrs.get("val_f1"),
            "best_overfit_gap": best.user_attrs.get("overfit_gap"),
            "n_trials": self.n_trials,
            "params": best_params,
        }

        logger.info(
            f"  LSTM best: score={best.value:.4f}, "
            f"acc={best.user_attrs.get('val_accuracy')}, "
            f"f1={best.user_attrs.get('val_f1')}, "
            f"gap={best.user_attrs.get('overfit_gap')}"
        )
        return best_params

    def tune_all(
        self, df: pd.DataFrame, feature_cols: List[str],
        target_col: str = "Target",
        models: Optional[List[str]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Tune all specified models (default: xgboost, rf, lstm).

        Returns dict: model_name -> best_params.
        """
        if models is None:
            models = ["xgboost", "rf", "lstm"]

        logger.info(
            f"Starting hyperparameter optimization for {models} "
            f"({self.n_trials} trials each, {self.max_folds} CV folds)"
        )

        results = {}
        for model_name in models:
            if model_name == "xgboost":
                results["xgboost"] = self.tune_xgboost(df, feature_cols, target_col)
            elif model_name == "rf":
                results["rf"] = self.tune_rf(df, feature_cols, target_col)
            elif model_name == "lstm":
                results["lstm"] = self.tune_lstm(df, feature_cols, target_col)
            else:
                logger.warning(f"Unknown model '{model_name}' -- skipping")

        return results

    def print_results(self) -> None:
        """Print a summary of tuning results."""
        if not self.study_results:
            print("  No tuning results available.")
            return

        print("\n  Hyperparameter Optimization Results")
        print("  " + "=" * 55)

        for model_name, info in self.study_results.items():
            print(f"\n  {model_name.upper()}")
            print(f"    Composite Score : {info['best_score']:.4f}")
            print(f"    Val Accuracy    : {info['best_accuracy']}")
            print(f"    Val F1          : {info['best_f1']}")
            print(f"    Overfit Gap     : {info['best_overfit_gap']}")
            print(f"    Trials          : {info['n_trials']}")
            print(f"    Best params:")
            for k, v in info["params"].items():
                # Skip fixed params
                if k in ("eval_metric", "early_stopping_rounds",
                         "random_state", "n_jobs"):
                    continue
                print(f"      {k:<25} = {v}")

        print("  " + "=" * 55)

    def get_tuned_params(self) -> Dict[str, Dict[str, Any]]:
        """Return best params for all tuned models."""
        return self.best_params.copy()

    def save_results(self, path: str) -> None:
        """Save tuning results to a JSON file."""
        import json
        # Convert numpy types for JSON serialization
        def _convert(obj):
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, (np.floating,)):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj

        serializable = {}
        for model_name, info in self.study_results.items():
            serializable[model_name] = {
                k: _convert(v) if not isinstance(v, dict)
                else {kk: _convert(vv) for kk, vv in v.items()}
                for k, v in info.items()
            }

        with open(path, "w") as f:
            json.dump(serializable, f, indent=2, default=_convert)
        logger.info(f"Tuning results saved to {path}")

    def load_results(self, path: str) -> Dict[str, Dict[str, Any]]:
        """Load previously saved tuning results and set best_params."""
        import json
        with open(path, "r") as f:
            results = json.load(f)

        self.study_results = results
        self.best_params = {}
        for model_name, info in results.items():
            if "params" in info:
                self.best_params[model_name] = info["params"]

        logger.info(f"Loaded tuning results from {path} ({list(results.keys())})")
        return self.best_params
