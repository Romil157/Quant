"""
src/quant/data/providers/bhavcopy.py

NSE Capital Market (CM) Bhavcopy daily archive provider.
Parses official legacy and UDiFF NSE Bhavcopy CSV files containing EOD OHLCV
and delivery volume/percentage data.
"""

from __future__ import annotations

import logging
import zlib
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quant.data.provenance import attach_provenance
from quant.data.providers.base import (
    DataNotAvailableError,
    MarketDataProvider,
    SymbolNotFoundError,
)

logger = logging.getLogger(__name__)

# Standard Bhavcopy timeframe is EOD (1d)
_BHAVCOPY_TIMEFRAMES = ["1d"]


class NSEBhavcopyProvider(MarketDataProvider):
    """
    Market data provider that ingests official National Stock Exchange of India (NSE)
    Capital Market (CM) daily Bhavcopy CSV files (both legacy and UDiFF formats).

    Extracts standard OHLCV plus statutory delivery metrics when present:
    - delivery_qty (shares settled by physical delivery; NaN if absent in archive)
    - delivery_pct (fraction in [0, 1] settled by delivery; NaN if absent in archive)

    Note:
        Synthetic fallback is disabled by default (`auto_generate_mock=False`).
        Synthetic data is only generated when explicitly requested.
    """

    def __init__(
        self,
        data_root: Path | str = Path("data/bhavcopy"),
        auto_generate_mock: bool = False,
        **_kwargs,
    ):
        self.data_root = Path(data_root)
        self.auto_generate_mock = auto_generate_mock
        self._cache: dict[str, pd.DataFrame] = {}

    def get_historical_data(
        self,
        symbol: str,
        start: datetime,
        end: datetime,
        timeframe: str = "1d",
    ) -> pd.DataFrame:
        """Get historical EOD data with delivery statistics for an NSE symbol."""
        if timeframe not in _BHAVCOPY_TIMEFRAMES:
            raise DataNotAvailableError(
                f"NSE Bhavcopy only supports EOD '1d' timeframe, got {timeframe!r}. "
                "Intraday data requires a commercial vendor (Kite Connect, Global Datafeeds, TruData)."
            )

        clean_sym = symbol.strip().upper()
        raw_sym = clean_sym[:-3] if clean_sym.endswith(".NS") else clean_sym

        df = self._load_from_archives(raw_sym, start, end)

        if df is None or df.empty:
            if self.auto_generate_mock:
                logger.warning(
                    "No Bhavcopy CSV data found for %s; generating explicit synthetic fallback.",
                    clean_sym,
                )
                df = self._generate_synthetic_bhavcopy(clean_sym, start, end)
            else:
                raise SymbolNotFoundError(
                    f"No Bhavcopy data found for {symbol} between {start} and {end} in {self.data_root}"
                )

        return df

    def get_available_symbols(self) -> list[str]:
        """List symbols discovered in local Bhavcopy archive files."""
        if not self.data_root.exists():
            return []

        symbols: set[str] = set()
        for csv_file in sorted(self.data_root.glob("*.csv")):
            try:
                sample_df = pd.read_csv(csv_file, nrows=200)
                col_map = {c.strip().upper(): c for c in sample_df.columns}
                sym_key = next(
                    (col_map[k] for k in ("SYMBOL", "TCKRSYMB") if k in col_map),
                    None,
                )
                if sym_key:
                    symbols.update(
                        f"{str(s).strip().upper()}.NS"
                        for s in sample_df[sym_key].dropna().unique()
                    )
            except Exception as exc:
                logger.warning("Failed scanning Bhavcopy file %s: %s", csv_file, exc)
                continue
        return sorted(symbols)

    def get_available_timeframes(self) -> list[str]:
        return list(_BHAVCOPY_TIMEFRAMES)

    def _load_from_archives(
        self, raw_symbol: str, start: datetime, end: datetime
    ) -> pd.DataFrame | None:
        """Parse local legacy and UDiFF Bhavcopy CSV files for the symbol in [start, end]."""
        if not self.data_root.exists():
            return None

        records: list[dict[str, Any]] = []
        for csv_path in sorted(self.data_root.glob("*.csv")):
            try:
                df = pd.read_csv(csv_path)
                df.columns = [c.strip().upper() for c in df.columns]

                # Filter series for equity ('EQ') across legacy (SERIES) and UDiFF (SCTYSRS)
                series_col = next((c for c in ("SERIES", "SCTYSRS") if c in df.columns), None)
                if series_col is not None:
                    df = df[df[series_col].astype(str).str.strip().str.upper() == "EQ"]

                sym_col = next((c for c in ("SYMBOL", "TCKRSYMB") if c in df.columns), None)
                if sym_col is None:
                    continue

                df = df[df[sym_col].astype(str).str.strip().str.upper() == raw_symbol]
                if df.empty:
                    continue

                date_col = next(
                    (c for c in ("DATE1", "TIMESTAMP", "TRADEDATE", "TRADDT") if c in df.columns),
                    None,
                )
                if date_col is None:
                    continue

                for _, row in df.iterrows():
                    raw_dt = row.get(date_col)
                    if pd.isna(raw_dt):
                        continue
                    date_val = pd.to_datetime(str(raw_dt).strip())
                    if not (start <= date_val <= end):
                        continue

                    open_p = float(self._first_present(row, ("OPEN_PRICE", "OPEN", "OPNPRIC"), 0.0))
                    high_p = float(self._first_present(row, ("HIGH_PRICE", "HIGH", "HGHPRIC"), 0.0))
                    low_p = float(self._first_present(row, ("LOW_PRICE", "LOW", "LWPRIC"), 0.0))
                    close_p = float(self._first_present(row, ("CLOSE_PRICE", "CLOSE", "CLSPRIC"), 0.0))
                    vol = float(
                        self._first_present(
                            row,
                            ("TTL_TRD_QNTY", "TOTTRDQTY", "TTLTRADGVOL", "VOLUME"),
                            0.0,
                        )
                    )

                    deliv_qty_raw = self._first_present(row, ("DELIV_QTY", "DELIVERY_QTY"), None)
                    deliv_qty = float(deliv_qty_raw) if deliv_qty_raw is not None else np.nan

                    deliv_per_raw = self._first_present(row, ("DELIV_PER", "DELIVERY_PCT"), None)
                    if deliv_per_raw is not None:
                        deliv_pct = float(deliv_per_raw) / 100.0
                    elif not np.isnan(deliv_qty) and vol > 0:
                        deliv_pct = deliv_qty / vol
                    else:
                        deliv_pct = np.nan

                    records.append(
                        {
                            "timestamp": date_val,
                            "open": open_p,
                            "high": high_p,
                            "low": low_p,
                            "close": close_p,
                            "volume": vol,
                            "delivery_qty": deliv_qty,
                            "delivery_pct": deliv_pct,
                        }
                    )
            except Exception as exc:
                logger.warning("Failed parsing Bhavcopy CSV %s: %s", csv_path, exc)
                continue

        if not records:
            return None

        result = (
            pd.DataFrame(records)
            .drop_duplicates(subset=["timestamp"], keep="last")
            .set_index("timestamp")
            .sort_index()
        )
        attach_provenance(
            result,
            provider="bhavcopy",
            symbol=f"{raw_symbol}.NS",
            frequency="1d",
            adjustment_mode="raw",
            timezone="Asia/Kolkata",
            is_synthetic=False,
        )
        return result

    @staticmethod
    def _first_present(row: pd.Series, keys: tuple[str, ...], default: Any) -> Any:
        for key in keys:
            if key in row and pd.notna(row[key]):
                val = row[key]
                if isinstance(val, str) and val.strip() in ("", "-", "NA"):
                    continue
                return val
        return default

    def _generate_synthetic_bhavcopy(
        self, symbol: str, start: datetime, end: datetime
    ) -> pd.DataFrame:
        """Deterministic synthetic Bhavcopy generator (only when auto_generate_mock=True)."""
        seed = zlib.crc32(symbol.encode("utf-8")) & 0xFFFFFFFF
        rng = np.random.default_rng(seed)

        dates = pd.date_range(start=start, end=end, freq="B")
        if len(dates) == 0:
            dates = pd.DatetimeIndex([pd.Timestamp(start)])

        n = len(dates)
        base_price = 2500.0 if "NIFTY" in symbol else 1200.0
        ret_series = rng.normal(0.0005, 0.015, size=n)
        closes = base_price * np.exp(np.cumsum(ret_series))

        highs = closes * (1.0 + rng.uniform(0.002, 0.012, size=n))
        lows = closes * (1.0 - rng.uniform(0.002, 0.012, size=n))
        opens = lows + (highs - lows) * rng.uniform(0.2, 0.8, size=n)
        volumes = rng.lognormal(mean=14.0, sigma=0.5, size=n)

        deliv_pct = rng.uniform(0.25, 0.75, size=n)
        deliv_qty = volumes * deliv_pct

        df = pd.DataFrame(
            {
                "open": opens,
                "high": highs,
                "low": lows,
                "close": closes,
                "volume": volumes,
                "delivery_qty": deliv_qty,
                "delivery_pct": deliv_pct,
            },
            index=dates,
        )
        df.index.name = "timestamp"
        attach_provenance(
            df,
            provider="bhavcopy_synthetic",
            symbol=symbol,
            frequency="1d",
            adjustment_mode="raw",
            timezone="Asia/Kolkata",
            is_synthetic=True,
        )
        return df
