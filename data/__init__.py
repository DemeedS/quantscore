"""Data pipeline: pluggable OHLCV sources -> one canonical DataFrame.

    from data import DataConfig, load_bars

    df = load_bars(DataConfig())              # Alpaca BTC/USD 1h, ~2y + warm-up

`load_bars` resolves the window (padding `warmup_bars` before the analysis
start), fetches via the parquet cache, and gap-checks the result. The frame
INCLUDES the warm-up region — QuantScore needs it; consumers report on bars
from `DataConfig.resolve_window()[1]` (analysis_start) onward.
"""

from __future__ import annotations

import pandas as pd

from .alpaca_source import AlpacaSource
from .base import (CANONICAL_COLUMNS, DataGapError, DataSource, GapReport,
                   check_gaps, clean, gap_report)
from .cache import BarCache, fetch_with_cache
from .ccxt_source import CcxtSource
from .config import DataConfig, bar_delta

__all__ = [
    "AlpacaSource", "BarCache", "CANONICAL_COLUMNS", "CcxtSource",
    "DataConfig", "DataGapError", "DataSource", "GapReport", "bar_delta",
    "check_gaps", "clean", "fetch_with_cache", "gap_report", "load_bars",
    "make_source",
]


def make_source(cfg: DataConfig) -> DataSource:
    if cfg.source == "alpaca":
        return AlpacaSource()
    if cfg.source == "ccxt":
        if not cfg.exchange:
            raise ValueError(
                "source='ccxt' requires DataConfig.exchange — deliberately no "
                "default until Roman's TradingView symbol is confirmed"
            )
        return CcxtSource(cfg.exchange)
    raise ValueError(f"unknown source {cfg.source!r}; expected 'alpaca' or 'ccxt'")


def load_bars(cfg: DataConfig = DataConfig(),
              source: DataSource | None = None) -> pd.DataFrame:
    """Fetch, cache, clean, and gap-check bars for cfg's window (warm-up
    included). `source` overrides cfg.source — used by tests to stay offline."""
    fetch_start, _analysis_start, end = cfg.resolve_window()
    src = source if source is not None else make_source(cfg)
    df = fetch_with_cache(src, cfg.symbol, cfg.timeframe, fetch_start, end,
                          BarCache(cfg.cache_dir), exchange=cfg.exchange)
    check_gaps(df, cfg.timeframe, cfg.max_gap_fraction)
    return df
