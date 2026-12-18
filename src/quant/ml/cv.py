"""Time-series cross-validation and model evaluation."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)


@dataclass
class TimeSeriesCVConfig:
    """Configuration for time-series cross-validation."""
    n_splits: int = 5
    train_size: int | None = None  # None = expanding
    test_size: int = 63  # ~3 months
    gap: int = 0  # Embargo gap between train and test
    step: int | None = None  # Step between folds, None = test_size
    expanding: bool = True  # Expanding vs rolling window
    anchor: str = "end"  # "end" or "start" - anchor point for rolling


@dataclass
class CVResult:
    """Result of a single CV fold."""
    fold: int
    train_start: datetime
    train_end: datetime
    test_start: datetime
    test_end: datetime
    train_score: float
    test_score: float
    model: Any
    predictions: pd.Series
    actuals: pd.Series


@dataclass
class CVSummary:
    """Aggregated CV results."""
    fold_results: list[CVResult]
    mean_train_score: float
    std_train_score: float
    mean_test_score: float
    std_test_score: float
    mean_fit_time: float
    score_stability: float  # 1 - CV of test scores


class TimeSeriesCV:
    """Time-series cross-validation with walk-forward splits."""

    def __init__(self, config: TimeSeriesCVConfig):
        self.config = config

    def split(self, X: pd.DataFrame, y: pd.Series | None = None) -> list[tuple]:
        """Generate train/test indices for each fold."""
        n = len(X)
        indices = np.arange(n)

        step = self.config.test_size if self.config.step is None else self.config.step

        folds = []

        if self.config.expanding:
            # Expanding window: train grows, test fixed size
            min_train = self.config.train_size or self.config.test_size * 2
            start = min_train
        else:
            # Rolling window: fixed train size
            if self.config.train_size is None:
                raise ValueError("train_size required for rolling window")
            start = self.config.train_size

        for _fold, i in enumerate(range(start, n - self.config.test_size + 1, step)):
            if self.config.expanding:
                train_start_idx = 0
                train_end_idx = i - self.config.gap - 1
            else:
                train_size = self.config.train_size or self.config.test_size * 2
                train_start_idx = i - train_size
                train_end_idx = i - self.config.gap - 1

            if train_end_idx < train_start_idx:
                continue

            test_start_idx = train_end_idx + 1 + self.config.gap
            test_end_idx = test_start_idx + self.config.test_size - 1

            if test_end_idx >= n:
                break

            train_idx = indices[train_start_idx:train_end_idx + 1]
            test_idx = indices[test_start_idx:test_end_idx + 1]

            folds.append((train_idx, test_idx))

        return folds

    def get_fold_dates(self, X: pd.DataFrame, fold: tuple) -> tuple:
        """Get date boundaries for a fold."""
        train_idx, test_idx = fold
        return (
            X.index[train_idx[0]],
            X.index[train_idx[-1]],
            X.index[test_idx[0]],
            X.index[test_idx[-1]],
        )


def cross_validate(
    model: BaseEstimator,
    X: pd.DataFrame,
    y: pd.Series,
    cv: TimeSeriesCV,
    scoring: Callable[[np.ndarray, np.ndarray], float] | None = None,
    fit_params: dict[str, Any] | None = None,
    return_models: bool = False,
) -> CVSummary:
    """
    Run time-series cross-validation.

    Args:
        model: sklearn-compatible estimator
        X: Features DataFrame
        y: Target Series
        cv: TimeSeriesCV instance
        scoring: Scoring function (y_true, y_pred) -> float
        fit_params: Additional params for model.fit()
        return_models: Whether to store fitted models

    Returns:
        CVSummary with all fold results
    """
    if scoring is None:
        scoring = r2_score

    folds = cv.split(X, y)
    fit_params = fit_params or {}

    results = []
    fit_times = []

    for fold_idx, (train_idx, test_idx) in enumerate(folds):
        train_start, train_end, test_start, test_end = cv.get_fold_dates(X, (train_idx, test_idx))

        # Split data
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        # Skip if not enough data
        if len(X_train) < 10 or len(X_test) < 5:
            continue

        # Clone and fit model
        fold_model = clone(model)

        import time
        t0 = time.time()
        fold_model.fit(X_train, y_train, **fit_params)
        fit_time = time.time() - t0
        fit_times.append(fit_time)

        # Predict
        y_train_pred = fold_model.predict(X_train)
        y_test_pred = fold_model.predict(X_test)

        # Score
        train_score = scoring(y_train, y_train_pred)
        test_score = scoring(y_test, y_test_pred)

        # Store predictions
        preds = pd.Series(y_test_pred, index=X_test.index, name='pred')
        actuals = y_test.copy()
        actuals.name = 'actual'

        result = CVResult(
            fold=fold_idx,
            train_start=train_start,
            train_end=train_end,
            test_start=test_start,
            test_end=test_end,
            train_score=train_score,
            test_score=test_score,
            model=fold_model if return_models else None,
            predictions=preds,
            actuals=actuals,
        )
        results.append(result)

    if not results:
        raise ValueError("No valid folds produced")

    test_scores = [r.test_score for r in results]
    train_scores = [r.train_score for r in results]

    # Score stability = 1 - coefficient of variation
    score_stability = 1 - (np.std(test_scores) / (np.mean(test_scores) + 1e-8)) if np.mean(test_scores) != 0 else 0

    return CVSummary(
        fold_results=results,
        mean_train_score=float(np.mean(train_scores)),
        std_train_score=float(np.std(train_scores)),
        mean_test_score=float(np.mean(test_scores)),
        std_test_score=float(np.std(test_scores)),
        mean_fit_time=float(np.mean(fit_times)),
        score_stability=float(score_stability),
    )


def evaluate_model(
    model: BaseEstimator,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    task: str = "regression",
) -> dict:
    """Evaluate model on train and test sets."""
    model.fit(X_train, y_train)

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    metrics = {}

    if task == "regression":
        metrics['train_mse'] = mean_squared_error(y_train, y_train_pred)
        metrics['test_mse'] = mean_squared_error(y_test, y_test_pred)
        metrics['train_mae'] = mean_absolute_error(y_train, y_train_pred)
        metrics['test_mae'] = mean_absolute_error(y_test, y_test_pred)
        metrics['train_r2'] = r2_score(y_train, y_train_pred)
        metrics['test_r2'] = r2_score(y_test, y_test_pred)
        metrics['train_rmse'] = np.sqrt(metrics['train_mse'])
        metrics['test_rmse'] = np.sqrt(metrics['test_mse'])
    elif task == "classification":
        metrics['train_accuracy'] = accuracy_score(y_train, y_train_pred)
        metrics['test_accuracy'] = accuracy_score(y_test, y_test_pred)
        metrics['train_precision'] = precision_score(y_train, y_train_pred, average='weighted', zero_division=0)
        metrics['test_precision'] = precision_score(y_test, y_test_pred, average='weighted', zero_division=0)
        metrics['train_recall'] = recall_score(y_train, y_train_pred, average='weighted', zero_division=0)
        metrics['test_recall'] = recall_score(y_test, y_test_pred, average='weighted', zero_division=0)
        metrics['train_f1'] = f1_score(y_train, y_train_pred, average='weighted', zero_division=0)
        metrics['test_f1'] = f1_score(y_test, y_test_pred, average='weighted', zero_division=0)

    return metrics


def walk_forward_predict(
    model: BaseEstimator,
    X: pd.DataFrame,
    y: pd.Series,
    cv: TimeSeriesCV,
    retrain: bool = True,
) -> pd.DataFrame:
    """
    Generate walk-forward predictions.

    Args:
        model: Base estimator
        X: Features
        y: Target
        cv: TimeSeriesCV config
        retrain: Whether to retrain on each fold (True) or use single model (False)

    Returns:
        DataFrame with columns: actual, predicted, fold
    """
    folds = cv.split(X, y)
    all_preds = []

    if not retrain:
        # Train once on all data before first test
        first_fold = folds[0]
        train_idx = first_fold[0]
        model.fit(X.iloc[train_idx], y.iloc[train_idx])

    for fold_idx, (train_idx, test_idx) in enumerate(folds):
        if retrain:
            fold_model = clone(model)
            fold_model.fit(X.iloc[train_idx], y.iloc[train_idx])
        else:
            fold_model = model

        y_pred = fold_model.predict(X.iloc[test_idx])

        pred_df = pd.DataFrame({
            'actual': y.iloc[test_idx].values,
            'predicted': y_pred,
            'fold': fold_idx,
        }, index=X.index[test_idx])

        all_preds.append(pred_df)

    return pd.concat(all_preds).sort_index()


def purged_kfold_cv(
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    pct_embargo: float = 0.01,
    t1: pd.Series | None = None,
    allow_post_test: bool = False,
) -> list[tuple]:
    """Purged K-Fold CV (Lopez de Prado) with optional label-horizon purging.

    Args:
        X: Feature matrix indexed chronologically.
        y: Target series.
        n_splits: Number of folds.
        pct_embargo: Fraction of samples embargoed around test boundaries.
        t1: Optional Series mapping event start timestamps (index) to label end
            timestamps (values). Any training observation whose ``[t0, t1]``
            span overlaps a test fold interval is purged.
        allow_post_test: When False (default), keeps strictly causal forward
            splits (train precedes test). When True, enables full two-sided
            Purged K-Fold including post-embargo future folds.
    """
    n = len(X)
    indices = np.arange(n)
    embargo = int(n * pct_embargo)
    split_blocks = np.array_split(indices, n_splits)
    folds: list[tuple] = []

    for test_idx in split_blocks:
        if len(test_idx) == 0:
            continue
        test_start = int(test_idx[0])
        test_end = int(test_idx[-1]) + 1

        if allow_post_test:
            train_mask = np.ones(n, dtype=bool)
            train_mask[test_start:min(n, test_end + embargo)] = False
            train_mask[max(0, test_start - embargo):test_start] = False
        else:
            train_mask = np.zeros(n, dtype=bool)
            train_end = max(0, test_start - embargo)
            train_mask[:train_end] = True

        if t1 is not None and len(X.index) == n:
            test_t0 = X.index[test_start]
            test_t1_max = t1.iloc[test_idx].max() if len(t1) == n else X.index[test_end - 1]
            for tr_i in np.where(train_mask)[0]:
                tr_t0 = X.index[tr_i]
                tr_t1 = t1.iloc[tr_i] if tr_i < len(t1) else tr_t0
                if pd.notna(tr_t1) and pd.notna(test_t1_max) and (tr_t0 <= test_t1_max and tr_t1 >= test_t0):
                    train_mask[tr_i] = False

        train_idx = np.where(train_mask)[0]
        folds.append((train_idx, test_idx))

    return folds


def combinatorial_purged_cv(
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    n_test_splits: int = 2,
    pct_embargo: float = 0.01,
    t1: pd.Series | None = None,
) -> list[tuple]:
    """Combinatorial Purged K-Fold CV (Lopez de Prado) with label-span purging."""
    from itertools import combinations

    n = len(X)
    embargo = int(n * pct_embargo)
    split_blocks = np.array_split(np.arange(n), n_splits)

    test_combos = list(combinations(range(n_splits), n_test_splits))
    folds = []

    for combo in test_combos:
        test_indices_arr = np.concatenate([split_blocks[idx] for idx in combo])
        train_mask = np.ones(n, dtype=bool)
        train_mask[test_indices_arr] = False

        for fold_idx in combo:
            blk = split_blocks[fold_idx]
            if len(blk) == 0:
                continue
            start_e = max(0, int(blk[0]) - embargo)
            end_e = min(n, int(blk[-1]) + 1 + embargo)
            train_mask[start_e:end_e] = False

        if t1 is not None and len(X.index) == n and len(test_indices_arr) > 0:
            test_starts = X.index[test_indices_arr]
            test_ends = t1.iloc[test_indices_arr]
            for tr_i in np.where(train_mask)[0]:
                tr_t0 = X.index[tr_i]
                tr_t1 = t1.iloc[tr_i] if tr_i < len(t1) else tr_t0
                if pd.isna(tr_t1):
                    continue
                overlap = ((tr_t0 <= test_ends) & (tr_t1 >= test_starts)).any()
                if overlap:
                    train_mask[tr_i] = False

        train_indices = np.where(train_mask)[0]
        if len(train_indices) > 0 and len(test_indices_arr) > 0:
            folds.append((train_indices, test_indices_arr))

    return folds
