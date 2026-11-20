"""Unit tests for NSE Bhavcopy market data provider."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from quant.data.providers.base import DataNotAvailableError, SymbolNotFoundError
from quant.data.providers.bhavcopy import NSEBhavcopyProvider
from quant.data.providers.factory import ProviderFactory


def test_bhavcopy_provider_synthetic_generation():
    """Verify Bhavcopy provider generates EOD OHLCV with delivery volume and percentage."""
    provider = NSEBhavcopyProvider(auto_generate_mock=True)

    start = datetime(2024, 1, 1)
    end = datetime(2024, 1, 15)
    df = provider.get_historical_data("RELIANCE.NS", start=start, end=end)

    expected_cols = ["open", "high", "low", "close", "volume", "delivery_qty", "delivery_pct"]
    for col in expected_cols:
        assert col in df.columns

    assert df.index.name == "timestamp"
    assert len(df) > 0

    # High >= Low, Close > 0, Volume > 0
    assert (df["high"] >= df["low"]).all()
    assert (df["close"] > 0).all()
    assert (df["volume"] > 0).all()

    # Delivery percentage must be bounded between 0 and 1
    assert (df["delivery_pct"] >= 0.0).all()
    assert (df["delivery_pct"] <= 1.0).all()
    assert (df["delivery_qty"] <= df["volume"] * 1.01).all()


def test_bhavcopy_timeframe_enforcement():
    """Verify that requesting non-1d timeframes raises DataNotAvailableError."""
    provider = NSEBhavcopyProvider()
    with pytest.raises(DataNotAvailableError, match="only supports EOD '1d' timeframe"):
        provider.get_historical_data(
            "TCS.NS",
            start=datetime(2024, 1, 1),
            end=datetime(2024, 1, 5),
            timeframe="15m",
        )


def test_bhavcopy_csv_archive_parsing(tmp_path: Path):
    """Verify parsing of actual NSE Capital Market Bhavcopy format from disk."""
    bhav_csv = tmp_path / "sec_bhavdata_full_15012024.csv"
    bhav_csv.write_text(
        "SYMBOL, SERIES, DATE1, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, CLOSE_PRICE, TTL_TRD_QNTY, DELIV_QTY, DELIV_PER\n"
        "RELIANCE, EQ, 15-Jan-2024, 2750.00, 2785.00, 2740.00, 2775.50, 5000000, 2500000, 50.00\n"
        "RELIANCE, IL, 15-Jan-2024, 2750.00, 2785.00, 2740.00, 2775.50, 10000, 10000, 100.00\n"
        "TCS, EQ, 15-Jan-2024, 3850.00, 3900.00, 3840.00, 3890.00, 2000000, 1200000, 60.00\n",
        encoding="utf-8",
    )

    provider = NSEBhavcopyProvider(data_root=tmp_path, auto_generate_mock=False)

    df_reliance = provider.get_historical_data(
        "RELIANCE.NS",
        start=datetime(2024, 1, 10),
        end=datetime(2024, 1, 20),
    )

    assert len(df_reliance) == 1
    assert df_reliance.iloc[0]["open"] == 2750.00
    assert df_reliance.iloc[0]["close"] == 2775.50
    assert df_reliance.iloc[0]["volume"] == 5000000.0
    assert df_reliance.iloc[0]["delivery_qty"] == 2500000.0
    assert df_reliance.iloc[0]["delivery_pct"] == 0.50

    # Missing symbol with auto_generate_mock=False should raise SymbolNotFoundError
    with pytest.raises(SymbolNotFoundError):
        provider.get_historical_data(
            "NONEXISTENT.NS",
            start=datetime(2024, 1, 10),
            end=datetime(2024, 1, 20),
        )


def test_bhavcopy_factory_dispatch():
    """Verify ProviderFactory dispatches 'bhavcopy' and 'nse_bhavcopy'."""
    p1 = ProviderFactory.create_provider("bhavcopy")
    p2 = ProviderFactory.create_provider("nse_bhavcopy")

    assert isinstance(p1, NSEBhavcopyProvider)
    assert isinstance(p2, NSEBhavcopyProvider)
