"""Regression tests for Stage 5 data provenance, corporate actions, bars, and validation."""
from __future__ import annotations

from datetime import date, datetime

import pandas as pd
import pytest

from quant.data import (
    CorporateAction,
    CorporateActionRegistry,
    create_tick_imbalance_bars,
    create_volume_bars,
    download_data,
    validate_data,
)
from quant.data.providers.yfinance_provider import YFinanceProvider
from quant.data.validation import (
    validate_timezone_consistency,
    validate_trading_session_consistency,
)


def test_provenance_and_fingerprint_on_mock_and_validate() -> None:
    data = download_data(["NIFTYBEES.NS"], "2024-01-01", "2024-01-31", provider="mock")
    df = data["NIFTYBEES.NS"]
    prov = df.attrs.get("provenance")
    assert isinstance(prov, dict)
    assert prov["is_synthetic"] is True
    assert prov["exchange"] == "NSE"
    assert len(prov["fingerprint_sha256"]) == 64

    val = validate_data("NIFTYBEES.NS", "2024-01-01", "2024-01-31", provider="mock")
    assert val["is_synthetic"] is True
    assert val["provenance"]["fingerprint_sha256"] == prov["fingerprint_sha256"]


def test_corporate_action_split_adjustment_and_no_double_adjust() -> None:
    dates = pd.date_range("2024-01-01", periods=4, freq="B")
    raw_df = pd.DataFrame(
        {
            "open": [1000.0, 1000.0, 500.0, 510.0],
            "high": [1020.0, 1020.0, 510.0, 520.0],
            "low": [990.0, 990.0, 495.0, 505.0],
            "close": [1000.0, 1000.0, 500.0, 510.0],
            "volume": [10_000.0, 10_000.0, 20_000.0, 21_000.0],
        },
        index=dates,
    )
    raw_df.attrs["adjustment_mode"] = "raw"

    registry = CorporateActionRegistry(
        [
            CorporateAction(
                symbol="TATASTEEL.NS",
                ex_date=dates[2].date(),
                action_type="split",
                ratio=2.0,
            ),
            CorporateAction(
                symbol="OLDNAME.NS",
                ex_date=date(2023, 6, 1),
                action_type="symbol_change",
                new_symbol="NEWNAME.NS",
            ),
        ]
    )

    adj = registry.apply_adjustments(raw_df, "TATASTEEL.NS", target_mode="adjusted")
    assert adj.attrs["adjustment_mode"] == "adjusted"
    assert adj.iloc[0]["close"] == pytest.approx(500.0)
    assert adj.iloc[0]["volume"] == pytest.approx(20_000.0)
    assert adj.iloc[2]["close"] == pytest.approx(500.0)

    # Double-adjustment must raise
    with pytest.raises(ValueError, match="double-adjust"):
        registry.apply_adjustments(adj, "TATASTEEL.NS")

    assert registry.resolve_symbol("OLDNAME.NS", date(2023, 5, 1)) == "OLDNAME.NS"
    assert registry.resolve_symbol("OLDNAME.NS", date(2023, 7, 1)) == "NEWNAME.NS"


def test_tz_aware_ist_validation_and_nse_session_bounds() -> None:
    idx = pd.DatetimeIndex(
        ["2024-05-06 09:15:00", "2024-05-06 15:30:00"],
        tz="Asia/Kolkata",
        name="timestamp",
    )
    df = pd.DataFrame(
        {"open": [100.0, 101.0], "high": [102.0, 102.0], "low": [99.0, 100.0], "close": [101.0, 101.5]},
        index=idx,
    )
    tz_res = validate_timezone_consistency(df)
    assert tz_res.is_valid
    assert tz_res.metrics["timezone_issues"] == 0

    sess_res = validate_trading_session_consistency(df)
    assert sess_res.is_valid
    assert sess_res.metrics["session_violations"] == 0


def test_yfinance_preserves_ist_wall_clock(monkeypatch) -> None:
    yf = pytest.importorskip("yfinance")
    idx = pd.DatetimeIndex(["2024-05-06 09:15:00+05:30", "2024-05-06 10:15:00+05:30"], name="Datetime")
    fake_df = pd.DataFrame(
        {
            "Open": [100.0, 101.0],
            "High": [102.0, 103.0],
            "Low": [99.0, 100.0],
            "Close": [101.0, 102.0],
            "Volume": [10_000, 12_000],
        },
        index=idx,
    )
    monkeypatch.setattr(yf, "download", lambda *a, **k: fake_df)
    prov = YFinanceProvider()
    res = prov.get_historical_data("TCS.NS", datetime(2024, 5, 6), datetime(2024, 5, 6), timeframe="1h")
    # Wall-clock hours stay 09:15 / 10:15 IST (not shifted to 03:45 / 04:45 UTC)
    assert res.index[0].hour == 9
    assert res.index[0].minute == 15
    assert res.attrs["provenance"]["adjustment_mode"] == "adjusted"


def test_bars_non_default_index_and_ewma_tib() -> None:
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-05-06 09:15:00", periods=40, freq="1min"),
            "close": [100.0 + i * 0.2 for i in range(40)],
            "volume": [100.0] * 40,
        },
        index=range(100, 140),
    )
    vbars = create_volume_bars(df, volume_threshold=500.0)
    assert not vbars.empty

    tbars = create_tick_imbalance_bars(df, expected_imbalance_window=10, use_ewma=True)
    assert not tbars.empty
