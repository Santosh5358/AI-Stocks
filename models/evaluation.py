"""
Evaluation utilities: classification metrics (binary & 3-class),
model comparison, backtesting with BUY/HOLD/SELL logic, and
recommendation scoring.
"""

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)

LABEL_MAP_3CL = {0: "SELL", 1: "HOLD", 2: "BUY"}
LABEL_MAP_BIN = {0: "DOWN", 1: "UP"}


# ================================================================== #
#  Classification Metrics
# ================================================================== #
def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    model_name: str = "",
    num_classes: int = 2,
) -> Dict:
    """
    Compute classification metrics.  Works for both binary (2) and 3-class.
    y_prob: full probability matrix (n_samples × n_classes).
    """
    target_names = (
        ["SELL", "HOLD", "BUY"] if num_classes == 3 else ["DOWN", "UP"]
    )
    avg = "macro" if num_classes == 3 else "binary"
    pos_label = 1 if num_classes == 2 else None

    metrics: Dict = {
        "model": model_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average=avg,
                                     pos_label=pos_label, zero_division=0),
        "recall": recall_score(y_true, y_pred, average=avg,
                               pos_label=pos_label, zero_division=0),
        "f1": f1_score(y_true, y_pred, average=avg,
                       pos_label=pos_label, zero_division=0),
    }

    if y_prob is not None:
        try:
            if num_classes == 2:
                prob_col = y_prob[:, 1] if y_prob.ndim == 2 else y_prob
                metrics["roc_auc"] = roc_auc_score(y_true, prob_col)
            else:
                metrics["roc_auc"] = roc_auc_score(
                    y_true, y_prob, multi_class="ovr", average="macro"
                )
        except (ValueError, IndexError):
            metrics["roc_auc"] = np.nan

    cm = confusion_matrix(y_true, y_pred)
    metrics["confusion_matrix"] = cm.tolist()

    report = classification_report(
        y_true, y_pred, target_names=target_names, zero_division=0
    )
    metrics["report"] = report

    logger.info("=== %s ===  Acc=%.4f  F1=%.4f  AUC=%.4f",
                model_name, metrics["accuracy"], metrics["f1"],
                metrics.get("roc_auc", float("nan")))
    logger.info("\n%s", report)
    return metrics


def compare_models(results: List[Dict]) -> pd.DataFrame:
    rows = []
    for r in results:
        rows.append({
            "Model": r["model"],
            "Accuracy": r["accuracy"],
            "Precision": r["precision"],
            "Recall": r["recall"],
            "F1": r["f1"],
            "ROC_AUC": r.get("roc_auc", np.nan),
        })
    df = pd.DataFrame(rows).sort_values("F1", ascending=False).reset_index(drop=True)
    logger.info("\n=== Model Comparison ===\n%s", df.to_string(index=False))
    return df


# ================================================================== #
#  Backtesting
# ================================================================== #
class Backtester:
    """
    Strategy logic:
      BUY  (2) → go long
      HOLD (1) → keep previous position
      SELL (0) → stay flat / exit

    For binary models: 1 → long, 0 → flat.
    """

    def __init__(self, initial_capital: float = 100_000.0):
        self.initial_capital = initial_capital

    def run(
        self,
        df: pd.DataFrame,
        predictions: np.ndarray,
        model_name: str = "",
        num_classes: int = 2,
    ) -> Dict:
        n = len(predictions)
        bt = df.iloc[-n:].copy()
        bt["Prediction"] = predictions

        if num_classes == 3:
            # position: 1 if BUY, 0 if SELL, carry forward if HOLD
            position = []
            pos = 0
            for p in bt["Prediction"]:
                if p == 2:
                    pos = 1
                elif p == 0:
                    pos = 0
                # p == 1 → keep pos
                position.append(pos)
            bt["Position"] = position
        else:
            bt["Position"] = bt["Prediction"]

        bt["Daily_Return"] = bt["Close"].pct_change().fillna(0)
        bt["Strategy_Return"] = (
            bt["Daily_Return"] * bt["Position"].shift(1).fillna(0)
        )
        bt["Cum_Market"] = (1 + bt["Daily_Return"]).cumprod()
        bt["Cum_Strategy"] = (1 + bt["Strategy_Return"]).cumprod()
        bt["Equity"] = self.initial_capital * bt["Cum_Strategy"]

        total_ret = bt["Cum_Strategy"].iloc[-1] - 1
        mkt_ret = bt["Cum_Market"].iloc[-1] - 1

        sr = bt["Strategy_Return"]
        sharpe = sr.mean() / sr.std() * np.sqrt(252) if sr.std() > 0 else 0.
        cum_max = bt["Cum_Strategy"].cummax()
        dd = (bt["Cum_Strategy"] - cum_max) / cum_max
        max_dd = dd.min()

        tdays = bt[bt["Position"].shift(1) == 1]
        wins = (tdays["Daily_Return"] > 0).sum()
        n_trades = len(tdays)
        win_rate = wins / n_trades if n_trades > 0 else 0.

        stats = {
            "model": model_name,
            "total_return": total_ret, "market_return": mkt_ret,
            "alpha": total_ret - mkt_ret, "sharpe_ratio": sharpe,
            "max_drawdown": max_dd, "win_rate": win_rate,
            "total_trades": n_trades,
            "equity_curve": bt[["Close", "Equity", "Cum_Market", "Cum_Strategy"]],
        }

        logger.info("=== BT %s === Ret=%+.2f%%  Mkt=%+.2f%%  α=%+.2f%%  "
                     "Sharpe=%.3f  DD=%.2f%%  WR=%.1f%%",
                     model_name, total_ret * 100, mkt_ret * 100,
                     stats["alpha"] * 100, sharpe, max_dd * 100,
                     win_rate * 100)
        return stats


def compare_backtests(results: List[Dict]) -> pd.DataFrame:
    rows = []
    for r in results:
        rows.append({
            "Model": r["model"],
            "Return%": f"{r['total_return'] * 100:+.2f}",
            "Market%": f"{r['market_return'] * 100:+.2f}",
            "Alpha%": f"{r['alpha'] * 100:+.2f}",
            "Sharpe": f"{r['sharpe_ratio']:.3f}",
            "MaxDD%": f"{r['max_drawdown'] * 100:.2f}",
            "WinRate%": f"{r['win_rate'] * 100:.1f}",
            "Trades": r["total_trades"],
        })
    df = pd.DataFrame(rows)
    logger.info("\n=== Backtest Comparison ===\n%s", df.to_string(index=False))
    return df


# ================================================================== #
#  Recommendation Score
# ================================================================== #
def compute_recommendation_score(
    prob_matrix: np.ndarray,
    num_classes: int = 2,
) -> float:
    """
    Compute a single recommendation score ∈ [-1, 1] from the probability vector.
    Binary:  score = P(UP) - P(DOWN)
    3-class: score = P(BUY) - P(SELL)   (HOLD is neutral)
    """
    if num_classes == 3:
        return float(prob_matrix[2] - prob_matrix[0])
    return float(prob_matrix[1] - prob_matrix[0])


def score_to_recommendation(score: float, buy_thresh: float = 0.2,
                             sell_thresh: float = -0.2) -> str:
    """Convert score to BUY / HOLD / SELL label."""
    if score >= buy_thresh:
        return "BUY"
    if score <= sell_thresh:
        return "SELL"
    return "HOLD"
