"""Shared helper functions for CLI execution scripts."""
from __future__ import annotations

import argparse
import inspect
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from quant.backtest.execution import ExecutionConfig
from quant.portfolio.construction import PortfolioConstraints
from quant.strategies import create_strategy


def build_execution_config(cfg: dict[str, Any]) -> ExecutionConfig:
    """Construct ExecutionConfig from a dictionary config."""
    exec_cfg = cfg.get("execution", {})
    return ExecutionConfig(
        commission_bps=float(exec_cfg.get("commission_bps", 2.0)),
        spread_bps=float(exec_cfg.get("spread_bps", 1.0)),
        slippage_bps=float(exec_cfg.get("slippage_bps", 2.0)),
        market_impact_bps=float(exec_cfg.get("market_impact_bps", 0.0)),
    )


def build_constraints(cfg: dict[str, Any]) -> PortfolioConstraints:
    """Construct PortfolioConstraints from a dictionary config."""
    pf = cfg.get("portfolio", {})
    return PortfolioConstraints(
        max_position=float(pf.get("max_position", 1.0)),
        max_gross_exposure=float(pf.get("max_gross_exposure", 1.0)),
        max_net_exposure=float(pf.get("max_net_exposure", 1.0)),
        long_only=bool(pf.get("long_only", True)),
        target_volatility=pf.get("target_volatility"),
    )


def parse_strategy_kwargs(args: argparse.Namespace, strategy_cfg: dict[str, Any]) -> dict[str, Any]:
    """Merge CLI strategy overrides on top of YAML strategy params."""
    params: dict[str, Any] = dict(strategy_cfg.get("params", {}))
    if getattr(args, "lookback", None) is not None:
        params["lookback"] = args.lookback
    if getattr(args, "top_n", None) is not None:
        params["top_n"] = args.top_n
    if getattr(args, "rebalance_freq", None) is not None:
        params["rebalance_freq"] = args.rebalance_freq
    return params


def filter_strategy_params(strategy_cls: type, params: dict[str, Any]) -> dict[str, Any]:
    """Keep only kwargs that the strategy's __init__ actually accepts."""
    sig = inspect.signature(strategy_cls.__init__)
    accepted = {
        name for name, p in sig.parameters.items()
        if name != "self" and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
    }
    return {k: v for k, v in params.items() if k in accepted}


def strategy_factory(name: str):
    """Return a callable ``params -> Strategy`` for the registry strategy."""
    def factory(params: dict[str, Any]):
        try:
            return create_strategy(name, **params)
        except TypeError:
            return create_strategy(name)

    return factory
