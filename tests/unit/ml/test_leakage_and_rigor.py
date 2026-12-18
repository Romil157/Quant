"""Regression tests for Stage 7 ML leakage prevention and statistical rigor."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.analytics import calculate_dsr, calculate_sharpe
from quant.ml.cv import purged_kfold_cv
from quant.ml.features import FeatureConfig
from quant.ml.labeling import triple_barrier_labeling
from quant.ml.online import OnlineConfig, OnlineLearner
from quant.ml.pipeline import MLPipeline, MLPipelineConfig


def _make_ohlcv(n: int = 350) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(7)
    dates = pd.date_range("2022-01-01", periods=n, freq="B")
    prices = 100.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n)))
    return {
        "NIFTYBEES.NS": pd.DataFrame(
            {
                "open": prices * 0.999,
                "high": prices * 1.005,
                "low": prices * 0.995,
                "close": prices,
                "volume": rng.integers(100_000, 500_000, n),
            },
            index=dates,
        )
    }


def test_ml_pipeline_no_future_leakage_into_train_or_cv() -> None:
    """Perturbing future test prices must leave train preprocessing and CV scores identical."""
    data_a = _make_ohlcv(500)
    data_b = {"NIFTYBEES.NS": data_a["NIFTYBEES.NS"].copy()}
    # Corrupt only the final 20% test horizon massively
    split_pt = int(500 * 0.8) + 10
    data_b["NIFTYBEES.NS"].iloc[split_pt:] *= 10.0

    cfg = MLPipelineConfig(
        feature_config=FeatureConfig(target_horizon=5),
        model_name="ridge",
        task="regression",
        test_size=0.2,
    )
    res_a = MLPipeline(cfg).fit(data_a)
    res_b = MLPipeline(cfg).fit(data_b)

    assert res_a.cv_summary is not None and res_b.cv_summary is not None
    assert res_a.cv_summary.mean_test_score == pytest.approx(res_b.cv_summary.mean_test_score, abs=1e-9)
    assert res_a.feature_pipeline.clip_stats == res_b.feature_pipeline.clip_stats


def test_purged_kfold_cv_respects_t1_label_horizon() -> None:
    """Training indices whose label horizon [t0, t1] overlaps test fold are purged."""
    idx = pd.date_range("2024-01-01", periods=100, freq="B")
    X = pd.DataFrame({"f": np.arange(100, dtype=float)}, index=idx)
    y = pd.Series(np.arange(100, dtype=float), index=idx)
    t1 = pd.Series(idx + pd.Timedelta(days=10), index=idx)

    folds = purged_kfold_cv(X, y, n_splits=5, pct_embargo=0.0, t1=t1, allow_post_test=True)
    assert len(folds) == 5
    for tr, te in folds:
        te_start = idx[te[0]]
        te_end = t1.iloc[te].max()
        for tr_i in tr:
            assert not (idx[tr_i] <= te_end and t1.iloc[tr_i] >= te_start)


def test_triple_barrier_vertical_zero_and_duplicate_index() -> None:
    """Vertical timeout with min_ret=0 emits 0, and duplicate timestamps do not crash."""
    idx = pd.DatetimeIndex(
        ["2024-01-01", "2024-01-02", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    )
    prices = pd.Series([100.0, 100.1, 100.2, 100.3, 100.4, 100.5], index=idx)
    res = triple_barrier_labeling(
        prices,
        events=pd.DatetimeIndex(["2024-01-01", "2024-01-02"]),
        pt_sl=(10.0, 10.0),  # Wide barriers so vertical timeout hits
        holding_period=2,
        min_ret=0.0,
    )
    assert len(res) == 2
    assert (res["label"] == 0).all()


def test_online_learner_incremental_classes_and_scaler() -> None:
    """OnlineLearner handles batches where batch 1 misses a class via explicit classes list."""
    X1 = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0], "b": [1.0, 0.0, 1.0, 0.0]})
    y1 = pd.Series([0, 0, 0, 0])
    X2 = pd.DataFrame({"a": [4.0, 5.0, 6.0, 7.0], "b": [0.0, 1.0, 0.0, 1.0]})
    y2 = pd.Series([1, 1, 0, 1])

    learner = OnlineLearner(OnlineConfig(model_type="sgd", task="classification"))
    learner.partial_fit(X1, y1, classes=[0, 1])
    learner.partial_fit(X2, y2)
    assert learner.n_samples_seen == 8


def test_analytics_nan_frequency_and_dsr_variance() -> None:
    """calculate_sharpe handles NaNs/custom periods_per_year and DSR accepts sr_variance."""
    rets = pd.Series([0.01, np.nan, 0.02, -0.005, 0.015] * 20)
    sr_252 = calculate_sharpe(rets, periods_per_year=252)
    sr_52 = calculate_sharpe(rets, periods_per_year=52)
    assert np.isfinite(sr_252) and sr_252 > sr_52

    dsr = calculate_dsr(rets.dropna(), n_trials=20, sr_variance=0.5)
    assert dsr.expected_max_sharpe > 0.0
