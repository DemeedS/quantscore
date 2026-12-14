"""Backtester: QuantScore signals -> honest performance picture.

    from backtest import BacktestConfig, simulate, summarize

    result = simulate(df, signals, BacktestConfig(stop_method="atr"))
    stats  = summarize(result.trades)

All numbers are UNTRUSTED until the golden-master tests pass, and a single
in-sample backtest is optimistic by construction — see PHASE2_BRIEF.md.
"""

from .config import STOP_METHODS, BacktestConfig
from .engine import BacktestResult, SkippedSignal, Trade, simulate
from .metrics import (CONFIDENCE_BUCKETS, MIN_INTERPRETABLE_N, PortfolioResult,
                      buy_and_hold, confidence_buckets, portfolio_equity,
                      summarize)
from .stops import AtrStop, FixedPctStop, StructureStop, make_stop

__all__ = [
    "AtrStop", "BacktestConfig", "BacktestResult", "CONFIDENCE_BUCKETS",
    "FixedPctStop", "MIN_INTERPRETABLE_N", "PortfolioResult", "STOP_METHODS",
    "SkippedSignal", "StructureStop", "Trade", "buy_and_hold",
    "confidence_buckets", "make_stop", "portfolio_equity", "simulate",
    "summarize",
]
