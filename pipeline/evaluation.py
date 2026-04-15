"""
pipeline/evaluation.py
=======================
Comprehensive evaluation: accuracy, precision, recall, F1, ROC-AUC,
confusion matrix, per-model breakdown, and walk-forward equity curve.
"""

from __future__ import annotations
import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)

logger = logging.getLogger(__name__)


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray,
                          y_proba: Optional[np.ndarray] = None,
                          label: str = "Model") -> Dict:
    """
    Compute full classification metrics.

    Args:
        y_true: Ground truth labels (0/1)
        y_pred: Predicted labels (0/1)
        y_proba: Predicted probabilities for class 1 (optional)
        label: Name for logging

    Returns:
        Dict with all metrics.
    """
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    metrics = {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "samples": len(y_true),
        "up_ratio": round(y_true.mean(), 4),
        "pred_up_ratio": round(y_pred.mean(), 4),
    }

    if y_proba is not None:
        try:
            auc = roc_auc_score(y_true, y_proba)
            metrics["roc_auc"] = round(auc, 4)
        except Exception:
            metrics["roc_auc"] = None

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        metrics["true_neg"] = int(tn)
        metrics["false_pos"] = int(fp)
        metrics["false_neg"] = int(fn)
        metrics["true_pos"] = int(tp)

    logger.info(
        f"[{label}] Acc={acc:.4f}  Prec={prec:.4f}  Rec={rec:.4f}  "
        f"F1={f1:.4f}  AUC={metrics.get('roc_auc', 'N/A')}"
    )

    return metrics


def evaluate_per_model(y_true: np.ndarray,
                        model_probs: Dict[str, np.ndarray]) -> Dict[str, Dict]:
    """Evaluate each base model individually."""
    results = {}
    for name, proba in model_probs.items():
        preds = (proba >= 0.5).astype(int)
        results[name] = evaluate_predictions(y_true, preds, proba, label=name)
    return results


def walk_forward_backtest(df: pd.DataFrame, predictions: np.ndarray,
                            probabilities: np.ndarray,
                            initial_capital: float = 100000,
                            threshold: float = 0.5) -> Dict:
    """
    Simple walk-forward backtest:
    - Buy when predicted UP (prob >= threshold), sell at next close
    - Flat when predicted DOWN
    - Computes Sharpe, max drawdown, win rate

    Args:
        df: DataFrame with Close prices aligned to predictions
        predictions: Array of 0/1 predictions
        probabilities: Array of P(UP) values
        initial_capital: Starting capital
        threshold: Probability threshold for going long

    Returns:
        Dict with equity curve and performance metrics.
    """
    close = df["Close"].values
    returns = np.diff(close) / close[:-1]

    # Align: prediction[i] → take position at close[i], exit at close[i+1]
    n = min(len(predictions) - 1, len(returns))
    signals = (probabilities[:n] >= threshold).astype(float)

    strategy_returns = signals * returns[:n]
    cumulative = (1 + strategy_returns).cumprod()
    equity = initial_capital * cumulative

    # Buy & hold comparison
    bh_returns = returns[:n]
    bh_cumulative = (1 + bh_returns).cumprod()
    bh_equity = initial_capital * bh_cumulative

    # Metrics
    total_return = (equity[-1] / initial_capital - 1) * 100 if len(equity) > 0 else 0
    bh_total_return = (bh_equity[-1] / initial_capital - 1) * 100 if len(bh_equity) > 0 else 0

    # Sharpe (annualised)
    if strategy_returns.std() > 0:
        sharpe = np.sqrt(252) * strategy_returns.mean() / strategy_returns.std()
    else:
        sharpe = 0

    # Max drawdown
    peak = np.maximum.accumulate(equity)
    drawdown = (equity - peak) / peak
    max_dd = drawdown.min() * 100

    # Win rate
    trades = strategy_returns[signals > 0]
    win_rate = (trades > 0).mean() * 100 if len(trades) > 0 else 0
    n_trades = int(signals.sum())

    result = {
        "total_return_pct": round(total_return, 2),
        "buy_hold_return_pct": round(bh_total_return, 2),
        "sharpe_ratio": round(sharpe, 3),
        "max_drawdown_pct": round(max_dd, 2),
        "win_rate_pct": round(win_rate, 2),
        "n_trades": n_trades,
        "n_days": n,
        "equity_curve": equity.tolist(),
        "bh_equity_curve": bh_equity.tolist(),
    }

    logger.info(
        f"Backtest: Return={total_return:.1f}%  B&H={bh_total_return:.1f}%  "
        f"Sharpe={sharpe:.3f}  MaxDD={max_dd:.1f}%  WinRate={win_rate:.1f}%  "
        f"Trades={n_trades}"
    )

    return result


def print_full_report(metrics: Dict, per_model: Dict[str, Dict],
                       backtest: Optional[Dict] = None):
    """Print a formatted evaluation report."""
    print("\n" + "=" * 70)
    print("  STOCK PREDICTION — EVALUATION REPORT")
    print("=" * 70)

    print(f"\n{'Metric':<25} {'Value':>10}")
    print("-" * 36)
    for key in ["accuracy", "precision", "recall", "f1_score", "roc_auc"]:
        val = metrics.get(key)
        if val is not None:
            print(f"  {key:<23} {val:>10.4f}")

    print(f"\n  {'Samples':<23} {metrics['samples']:>10}")
    print(f"  {'Actual UP ratio':<23} {metrics['up_ratio']:>10.4f}")
    print(f"  {'Predicted UP ratio':<23} {metrics['pred_up_ratio']:>10.4f}")

    if "true_pos" in metrics:
        print(f"\n  Confusion Matrix:")
        print(f"    TP={metrics['true_pos']:>5}  FP={metrics['false_pos']:>5}")
        print(f"    FN={metrics['false_neg']:>5}  TN={metrics['true_neg']:>5}")

    print(f"\n{'Per-Model Breakdown':}")
    print("-" * 70)
    print(f"  {'Model':<12} {'Acc':>8} {'Prec':>8} {'Rec':>8} {'F1':>8} {'AUC':>8}")
    print(f"  {'-'*12} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
    for name, m in per_model.items():
        auc_str = f"{m.get('roc_auc', 0):.4f}" if m.get("roc_auc") else "  N/A "
        print(f"  {name:<12} {m['accuracy']:>8.4f} {m['precision']:>8.4f} "
              f"{m['recall']:>8.4f} {m['f1_score']:>8.4f} {auc_str:>8}")

    if backtest:
        print(f"\n{'Walk-Forward Backtest':}")
        print("-" * 50)
        print(f"  {'Strategy Return':<25} {backtest['total_return_pct']:>10.2f}%")
        print(f"  {'Buy & Hold Return':<25} {backtest['buy_hold_return_pct']:>10.2f}%")
        print(f"  {'Sharpe Ratio':<25} {backtest['sharpe_ratio']:>10.3f}")
        print(f"  {'Max Drawdown':<25} {backtest['max_drawdown_pct']:>10.2f}%")
        print(f"  {'Win Rate':<25} {backtest['win_rate_pct']:>10.2f}%")
        print(f"  {'Total Trades':<25} {backtest['n_trades']:>10}")

    print("\n" + "=" * 70)
