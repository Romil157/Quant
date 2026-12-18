"""Data management and ingestion module."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from quant.data.bars import (
    create_dollar_bars,
    create_tick_imbalance_bars,
    create_volume_bars,
)
from quant.data.calendar import (
    NSEHolidayCalendar,
    get_settlement_date,
    is_muhurat_trading_day,
)
from quant.data.corporate_actions import CorporateAction, CorporateActionRegistry
from quant.data.provenance import DatasetMetadata, attach_provenance, compute_dataframe_fingerprint
from quant.data.providers.bhavcopy import NSEBhavcopyProvider
from quant.data.providers.factory import ProviderFactory
from quant.data.validation import run_full_validation_suite

__all__ = [
    "download_data",
    "validate_data",
    "create_volume_bars",
    "create_dollar_bars",
    "create_tick_imbalance_bars",
    "NSEHolidayCalendar",
    "is_muhurat_trading_day",
    "get_settlement_date",
    "NSEBhavcopyProvider",
    "CorporateAction",
    "CorporateActionRegistry",
    "DatasetMetadata",
    "attach_provenance",
    "compute_dataframe_fingerprint",
]


def download_data(
    symbols: list[str],
    start_date: str,
    end_date: str,
    provider: str = "mock",
    data_root: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Download data for given symbols using specified provider."""
    if provider == "mock":
        # Allow the MockProvider to actually respond for the requested symbols.
        prov = ProviderFactory.create_provider(provider, symbols=symbols)
    elif provider in ("bhavcopy", "nse_bhavcopy"):
        root = data_root or Path("data/bhavcopy")
        prov = ProviderFactory.create_provider(provider, data_root=root)
    else:
        root = data_root or Path("data/raw")
        prov = ProviderFactory.create_provider(provider, data_root=root)

    start = datetime.fromisoformat(start_date)
    end = datetime.fromisoformat(end_date)

    result: dict[str, pd.DataFrame] = {}
    for symbol in symbols:
        df = prov.get_historical_data(symbol, start, end)
        result[symbol] = df

    return result


def validate_data(
    symbol: str,
    start_date: datetime | str,
    end_date: datetime | str,
    provider: str = "mock",
    data_root: Path | None = None,
) -> dict[str, Any]:
    """Validate data quality for a symbol using the selected provider."""
    start = datetime.fromisoformat(start_date) if isinstance(start_date, str) else start_date

    end = datetime.fromisoformat(end_date) if isinstance(end_date, str) else end_date

    if provider == "mock":
        prov = ProviderFactory.create_provider(provider, symbols=[symbol])
    elif provider in ("bhavcopy", "nse_bhavcopy"):
        prov = ProviderFactory.create_provider(provider, data_root=data_root or Path("data/bhavcopy"))
    else:
        prov = ProviderFactory.create_provider(provider, data_root=data_root or Path("data/raw"))
    try:
        df = prov.get_historical_data(symbol, start, end)
        res = run_full_validation_suite(df, exclude_holidays=(provider != "mock"))
        return {
            "symbol": symbol,
            "provider": provider,
            "is_synthetic": bool(df.attrs.get("is_synthetic", provider == "mock")),
            "provenance": df.attrs.get("provenance", {}),
            "valid": res.is_valid,
            "issues": res.errors,
            "warnings": res.warnings,
            "metrics": res.metrics,
        }
    except Exception as e:
        return {
            "symbol": symbol,
            "provider": provider,
            "valid": False,
            "issues": [str(e)],
            "warnings": [],
            "metrics": {},
        }
