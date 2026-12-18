"""Corporate actions handling and point-in-time universe integrity."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal

import pandas as pd

from quant.data.provenance import AdjustmentMode

ActionType = Literal["split", "bonus", "dividend", "symbol_change", "delisting"]


@dataclass(frozen=True)
class CorporateAction:
    """Represents an Indian equity corporate action event."""

    symbol: str
    ex_date: date
    action_type: ActionType
    ratio: float = 1.0  # Split/bonus multiplier (>1 increases shares & lowers prior price)
    dividend_amount: float = 0.0  # Cash dividend per share in INR
    new_symbol: str | None = None
    notes: str = ""


class CorporateActionRegistry:
    """Deterministic corporate action processor guarding against double adjustment."""

    def __init__(self, actions: list[CorporateAction] | None = None) -> None:
        self._actions: list[CorporateAction] = list(actions or [])

    def add(self, action: CorporateAction) -> None:
        self._actions.append(action)

    def actions_for(self, symbol: str) -> list[CorporateAction]:
        sym = symbol.strip().upper()
        return sorted(
            [a for a in self._actions if a.symbol.strip().upper() == sym],
            key=lambda a: a.ex_date,
        )

    def apply_adjustments(
        self,
        df: pd.DataFrame,
        symbol: str,
        *,
        target_mode: AdjustmentMode = "adjusted",
    ) -> pd.DataFrame:
        """Apply backward split/bonus/dividend adjustments to a raw OHLCV series."""
        current_mode = str(df.attrs.get("adjustment_mode", "raw"))
        if current_mode != "raw":
            raise ValueError(
                f"Refusing to double-adjust {symbol}: DataFrame is already in "
                f"{current_mode!r} adjustment mode."
            )

        out = df.copy()
        if out.empty:
            out.attrs["adjustment_mode"] = target_mode
            return out

        ts_dates = pd.to_datetime(out.index).date
        price_cols = [c for c in ("open", "high", "low", "close") if c in out.columns]

        for act in reversed(self.actions_for(symbol)):
            prior_mask = pd.Series(ts_dates < act.ex_date, index=out.index)
            if not prior_mask.any():
                continue

            if act.action_type in ("split", "bonus"):
                if act.ratio <= 0:
                    raise ValueError(f"Invalid split/bonus ratio {act.ratio} for {symbol}")
                for col in price_cols:
                    out.loc[prior_mask, col] = out.loc[prior_mask, col] / act.ratio
                if "volume" in out.columns:
                    out.loc[prior_mask, "volume"] = out.loc[prior_mask, "volume"] * act.ratio
            elif act.action_type == "dividend" and target_mode == "total_return" and act.dividend_amount > 0 and "close" in out.columns:
                pre_ex_closes = out.loc[prior_mask, "close"]
                ref_close = float(pre_ex_closes.iloc[-1])
                if ref_close > act.dividend_amount:
                    factor = (ref_close - act.dividend_amount) / ref_close
                    for col in price_cols:
                        out.loc[prior_mask, col] = out.loc[prior_mask, col] * factor

        out.attrs["adjustment_mode"] = target_mode
        if "provenance" in out.attrs and isinstance(out.attrs["provenance"], dict):
            prov = dict(out.attrs["provenance"])
            prov["adjustment_mode"] = target_mode
            out.attrs["provenance"] = prov
        return out

    def get_delisting_date(self, symbol: str) -> date | None:
        for act in self.actions_for(symbol):
            if act.action_type == "delisting":
                return act.ex_date
        return None

    def resolve_symbol(self, symbol: str, as_of: date) -> str:
        """Resolve symbol ticker as of ``as_of`` following historical renames."""
        current = symbol.strip().upper()
        for act in sorted(self._actions, key=lambda a: a.ex_date):
            if (
                act.action_type == "symbol_change"
                and act.symbol.strip().upper() == current
                and act.new_symbol
                and as_of >= act.ex_date
            ):
                current = act.new_symbol.strip().upper()
        return current
