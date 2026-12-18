"""Dataset provenance and deterministic fingerprinting for AegisQuant."""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any, Literal

import pandas as pd

AdjustmentMode = Literal["raw", "adjusted", "total_return"]


@dataclass(frozen=True)
class DatasetMetadata:
    """Provenance record attached to every ingested or processed dataset."""

    provider: str
    retrieved_at: str
    exchange: str
    symbol: str
    start_date: str
    end_date: str
    frequency: str
    adjustment_mode: AdjustmentMode
    timezone: str
    validation_status: str
    fingerprint_sha256: str
    row_count: int
    is_synthetic: bool
    license_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_dataframe_fingerprint(df: pd.DataFrame) -> str:
    """Compute a deterministic SHA-256 fingerprint over index and OHLCV data."""
    hasher = hashlib.sha256()
    if df.empty:
        hasher.update(b"EMPTY")
        return hasher.hexdigest()

    cols = sorted(str(c) for c in df.columns)
    hasher.update("|".join(cols).encode("utf-8"))
    for idx_val in df.index:
        hasher.update(str(idx_val).encode("utf-8"))
    for col in cols:
        series = df[col]
        for val in series.to_numpy():
            hasher.update(f"{val!r};".encode())
    return hasher.hexdigest()


def infer_exchange_code(symbol: str) -> str:
    sym = symbol.strip().upper()
    if sym.endswith(".BO"):
        return "BSE"
    if sym.endswith(".NS"):
        return "NSE"
    return "NSE"


def attach_provenance(
    df: pd.DataFrame,
    *,
    provider: str,
    symbol: str,
    frequency: str = "1d",
    adjustment_mode: AdjustmentMode = "raw",
    timezone: str = "Asia/Kolkata",
    validation_status: str = "unvalidated",
    is_synthetic: bool = False,
    exchange: str | None = None,
    license_note: str = "",
) -> DatasetMetadata:
    """Compute fingerprint and attach DatasetMetadata to ``df.attrs['provenance']``."""
    start_str = str(df.index.min()) if not df.empty else ""
    end_str = str(df.index.max()) if not df.empty else ""
    meta = DatasetMetadata(
        provider=provider,
        retrieved_at=datetime.now(UTC).isoformat(),
        exchange=exchange or infer_exchange_code(symbol),
        symbol=symbol,
        start_date=start_str,
        end_date=end_str,
        frequency=frequency,
        adjustment_mode=adjustment_mode,
        timezone=timezone,
        validation_status=validation_status,
        fingerprint_sha256=compute_dataframe_fingerprint(df),
        row_count=len(df),
        is_synthetic=is_synthetic,
        license_note=license_note,
    )
    df.attrs["provenance"] = meta.to_dict()
    df.attrs["provider"] = provider
    df.attrs["is_synthetic"] = is_synthetic
    df.attrs["adjustment_mode"] = adjustment_mode
    return meta
