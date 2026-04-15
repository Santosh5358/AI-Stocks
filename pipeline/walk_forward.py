"""
pipeline/walk_forward.py
========================
Year-based expanding-window walk-forward validation for time-series data.

Avoids data leakage by ensuring training data is ALWAYS before test data,
splitting on calendar-year boundaries to simulate real trading conditions.

Example splits (with min_train_years=2):
    Fold 1:  Train 2020-2021  →  Test 2022
    Fold 2:  Train 2020-2022  →  Test 2023
    Fold 3:  Train 2020-2023  →  Test 2024
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class WalkForwardValidator:
    """
    Year-based expanding-window walk-forward cross-validator.

    Parameters
    ----------
    min_train_years : int
        Minimum number of calendar years required in the training window
        before the first test fold is created.  Default 2.
    test_months : int
        Number of months in each test window.  Default 12 (one full year).
        Use 6 for semi-annual folds if you have limited data.
    embargo_days : int
        Gap (in calendar days) between train and test sets to prevent
        look-ahead leakage from lagged features.  Default 0.
    expanding : bool
        If True (default), training window always starts from the earliest
        date in the dataset (expanding window).  If False, the training
        window slides forward (sliding window of fixed length).
    """

    def __init__(self, min_train_years: int = 2, test_months: int = 12,
                 embargo_days: int = 0, expanding: bool = True):
        self.min_train_years = min_train_years
        self.test_months = test_months
        self.embargo_days = embargo_days
        self.expanding = expanding

    # ── Public API ───────────────────────────────────────────────────

    def split(self, df: pd.DataFrame
              ) -> List[Tuple[np.ndarray, np.ndarray, Dict]]:
        """
        Generate walk-forward folds from *df*.

        The DataFrame must have a DatetimeIndex **or** a ``Date`` column.

        Returns
        -------
        folds : list of (train_indices, test_indices, fold_info)
            - train_indices : np.ndarray of integer iloc positions
            - test_indices  : np.ndarray of integer iloc positions
            - fold_info     : dict with metadata (train_start, train_end,
              test_start, test_end, train_years, test_year, fold_num)
        """
        dates = self._extract_dates(df)
        years = sorted(dates.dt.year.unique())

        if len(years) < self.min_train_years + 1:
            logger.warning(
                f"Only {len(years)} years in data ({years}). "
                f"Need at least {self.min_train_years + 1} for walk-forward. "
                f"Falling back to single train/test split."
            )
            return self._fallback_split(df, dates, years)

        folds: List[Tuple[np.ndarray, np.ndarray, Dict]] = []
        fold_num = 0

        for i in range(self.min_train_years, len(years)):
            test_year = years[i]

            if self.expanding:
                train_years_list = years[:i]
            else:
                # Sliding window: keep only last min_train_years
                train_years_list = years[max(0, i - self.min_train_years):i]

            train_mask = dates.dt.year.isin(train_years_list)
            test_mask = dates.dt.year == test_year

            # Apply embargo: remove last embargo_days from training
            if self.embargo_days > 0:
                train_dates = dates[train_mask]
                if len(train_dates) > 0:
                    cutoff = train_dates.max() - pd.Timedelta(days=self.embargo_days)
                    train_mask = train_mask & (dates <= cutoff)

            train_idx = np.where(train_mask)[0]
            test_idx = np.where(test_mask)[0]

            if len(train_idx) < 50 or len(test_idx) < 10:
                logger.info(
                    f"Skipping fold: train={len(train_idx)}, "
                    f"test={len(test_idx)} (too small)"
                )
                continue

            fold_num += 1
            fold_info = {
                "fold_num": fold_num,
                "train_start": str(dates.iloc[train_idx[0]].date()),
                "train_end": str(dates.iloc[train_idx[-1]].date()),
                "test_start": str(dates.iloc[test_idx[0]].date()),
                "test_end": str(dates.iloc[test_idx[-1]].date()),
                "train_years": train_years_list,
                "test_year": test_year,
                "train_samples": len(train_idx),
                "test_samples": len(test_idx),
            }

            logger.info(
                f"Fold {fold_num}: Train {fold_info['train_start']}→"
                f"{fold_info['train_end']} ({len(train_idx)} rows), "
                f"Test {fold_info['test_start']}→{fold_info['test_end']} "
                f"({len(test_idx)} rows)"
            )

            folds.append((train_idx, test_idx, fold_info))

        if not folds:
            logger.warning("No valid folds created; falling back to single split.")
            return self._fallback_split(df, dates, years)

        return folds

    def get_n_splits(self, df: pd.DataFrame) -> int:
        """Return the number of folds that would be generated."""
        dates = self._extract_dates(df)
        years = sorted(dates.dt.year.unique())
        return max(0, len(years) - self.min_train_years)

    def summary(self, folds: List[Tuple[np.ndarray, np.ndarray, Dict]]) -> str:
        """Pretty-print fold structure."""
        lines = [
            f"Walk-Forward Validation: {len(folds)} folds "
            f"({'expanding' if self.expanding else 'sliding'} window)\n"
        ]
        for _, _, info in folds:
            train_yrs = ", ".join(str(y) for y in info["train_years"])
            lines.append(
                f"  Fold {info['fold_num']}: "
                f"Train [{train_yrs}] ({info['train_samples']} rows) → "
                f"Test [{info['test_year']}] ({info['test_samples']} rows)"
            )
        return "\n".join(lines)

    # ── Internals ────────────────────────────────────────────────────

    @staticmethod
    def _extract_dates(df: pd.DataFrame) -> pd.Series:
        """Get a DatetimeSeries from the DataFrame (index or column)."""
        if isinstance(df.index, pd.DatetimeIndex):
            return df.index.to_series().reset_index(drop=True)
        if "Date" in df.columns:
            return pd.to_datetime(df["Date"]).reset_index(drop=True)
        if "date" in df.columns:
            return pd.to_datetime(df["date"]).reset_index(drop=True)
        raise ValueError(
            "DataFrame must have a DatetimeIndex or a 'Date'/'date' column "
            "for walk-forward validation."
        )

    def _fallback_split(self, df: pd.DataFrame, dates: pd.Series,
                        years: List[int]
                        ) -> List[Tuple[np.ndarray, np.ndarray, Dict]]:
        """
        When there aren't enough years for proper walk-forward,
        fall back to a chronological 80/20 split.
        """
        n = len(df)
        split_point = int(n * 0.8)
        train_idx = np.arange(0, split_point)
        test_idx = np.arange(split_point, n)

        fold_info = {
            "fold_num": 1,
            "train_start": str(dates.iloc[0].date()),
            "train_end": str(dates.iloc[split_point - 1].date()),
            "test_start": str(dates.iloc[split_point].date()),
            "test_end": str(dates.iloc[n - 1].date()),
            "train_years": years[:-1] if len(years) > 1 else years,
            "test_year": years[-1],
            "train_samples": len(train_idx),
            "test_samples": len(test_idx),
            "fallback": True,
        }

        logger.info(
            f"Fallback split: Train {fold_info['train_start']}→"
            f"{fold_info['train_end']} ({len(train_idx)}), "
            f"Test {fold_info['test_start']}→{fold_info['test_end']} "
            f"({len(test_idx)})"
        )

        return [(train_idx, test_idx, fold_info)]


# ── Convenience function ─────────────────────────────────────────────

def create_walk_forward_splits(
    df: pd.DataFrame,
    min_train_years: int = 2,
    test_months: int = 12,
    embargo_days: int = 0,
    expanding: bool = True,
) -> List[Tuple[np.ndarray, np.ndarray, Dict]]:
    """
    Convenience wrapper around WalkForwardValidator.split().

    Parameters
    ----------
    df : pd.DataFrame
        Must have DatetimeIndex or 'Date' column.
    min_train_years : int
        Minimum years in training window before first fold.
    test_months : int
        Months per test window (default 12).
    embargo_days : int
        Gap between train/test to avoid leakage.
    expanding : bool
        Expanding (True) vs sliding (False) window.

    Returns
    -------
    List of (train_idx, test_idx, fold_info) tuples.
    """
    validator = WalkForwardValidator(
        min_train_years=min_train_years,
        test_months=test_months,
        embargo_days=embargo_days,
        expanding=expanding,
    )
    return validator.split(df)
