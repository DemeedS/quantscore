"""Parquet bar cache: fetch only what disk doesn't already have.

One parquet file per (source, exchange, symbol, timeframe). On a request the
cache fetches at most two slices from the network — a missing head (before
what's cached) and/or a missing tail (after it) — merges, persists, and
returns the requested window. A request fully inside the cached range makes
zero network calls (pinned by tests/test_data_cache.py).

Bars are labeled by OPEN time; a window [start, end) contains bars with
start <= open < end. Coverage is judged by the cached min/max timestamps —
interior gaps are the gap-checker's concern, not the cache's.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

from .base import DataSource, clean
from .config import bar_delta

logger = logging.getLogger("data")


def cache_key(source: str, exchange: str | None, symbol: str, timeframe: str) -> str:
    raw = "_".join(p for p in (source, exchange, symbol, timeframe) if p)
    return re.sub(r"[^A-Za-z0-9._-]", "-", raw) + ".parquet"


class BarCache:
    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir)

    def _path(self, key: str) -> Path:
        return self.cache_dir / key

    def load(self, key: str) -> pd.DataFrame | None:
        path = self._path(key)
        if not path.exists():
            return None
        return pd.read_parquet(path)

    def save(self, key: str, df: pd.DataFrame) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        df.to_parquet(self._path(key))


def fetch_with_cache(
    source: DataSource,
    symbol: str,
    timeframe: str,
    start: datetime,
    end: datetime,
    cache: BarCache,
    exchange: str | None = None,
) -> pd.DataFrame:
    """Return clean bars for [start, end), hitting the network only for
    sub-ranges the cache doesn't cover."""
    delta = bar_delta(timeframe)
    key = cache_key(source.name, exchange, symbol, timeframe)
    cached = cache.load(key)

    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    last_wanted = end_ts - delta          # open time of the final bar in-window

    pieces: list[pd.DataFrame] = []
    if cached is not None and len(cached):
        pieces.append(cached)
        cached_min, cached_max = cached.index[0], cached.index[-1]
        if start_ts < cached_min:
            logger.info("cache %s: fetching missing head %s -> %s",
                        key, start_ts, cached_min)
            pieces.append(clean(source.fetch(symbol, timeframe, start, cached_min)))
        if cached_max < last_wanted:
            logger.info("cache %s: fetching missing tail %s -> %s",
                        key, cached_max + delta, end_ts)
            pieces.append(clean(source.fetch(symbol, timeframe, cached_max + delta, end)))
        if len(pieces) == 1:
            logger.info("cache %s: full hit, no network", key)
    else:
        logger.info("cache %s: empty, fetching %s -> %s", key, start_ts, end_ts)
        pieces.append(clean(source.fetch(symbol, timeframe, start, end)))

    merged = clean(pd.concat(pieces)) if len(pieces) > 1 else pieces[0]
    if len(pieces) > 1 or cached is None:
        cache.save(key, merged)

    return merged.loc[(merged.index >= start_ts) & (merged.index < end_ts)]
