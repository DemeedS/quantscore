"""Daily macro series for regime filters (Test B): keyless Yahoo chart API.

ALIGNMENT CONTRACT (no lookahead, pinned by tests/test_macro.py): the close
for session date D becomes usable at the first hourly bar >= D+1 00:00 UTC
and is forward-filled until the next available close. This is deliberately
HOURS more conservative than reality (SPY's close exists ~21:00 UTC the same
day) — a regime read can be stale, never early. Weekends, holidays, and any
null rows (DX-Y.NYB ships hundreds) simply carry the last known value.

Caching: one CSV per symbol in the cache dir; if the file exists it is used
as-is, zero network (delete it to refresh). Macro dailies are tiny and the
regime SMAs only need history, not freshness to the hour.
"""

from __future__ import annotations

import json
import logging
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

logger = logging.getLogger("data")

_URL = ("https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
        "?period1={p1}&period2={p2}&interval=1d")
_UA = {"User-Agent": "Mozilla/5.0"}


def _cache_path(cache_dir: Path, symbol: str) -> Path:
    return Path(cache_dir) / ("yahoo_" + re.sub(r"[^A-Za-z0-9._-]", "-", symbol)
                              + "_1d.csv")


def fetch_daily_closes(symbol: str, start: datetime, end: datetime,
                       cache_dir: Path = Path("data/cache")) -> pd.Series:
    """Daily closes indexed by UTC-normalized session date, nulls dropped."""
    path = _cache_path(cache_dir, symbol)
    if path.exists():
        logger.info("macro %s: cache hit %s, no network", symbol, path.name)
        s = pd.read_csv(path, index_col=0, parse_dates=True)["close"]
        s.index = pd.DatetimeIndex(s.index, tz="UTC")
        return s
    url = _URL.format(symbol=urllib.request.quote(symbol),
                      p1=int(start.timestamp()), p2=int(end.timestamp()))
    with urllib.request.urlopen(urllib.request.Request(url, headers=_UA),
                                timeout=30) as r:
        data = json.load(r)
    result = data["chart"]["result"][0]
    ts = result["timestamp"]
    closes = result["indicators"]["quote"][0]["close"]
    s = pd.Series(closes, index=pd.to_datetime(ts, unit="s", utc=True),
                  name="close", dtype="float64").dropna()
    # Session-open timestamps -> the session's UTC calendar date.
    s.index = s.index.normalize()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    s.to_csv(path, index_label="date")
    logger.info("macro %s: fetched %d dailies %s -> %s", symbol, len(s),
                s.index[0].date(), s.index[-1].date())
    return s


def daily_to_hourly(daily: pd.Series, hourly_index: pd.DatetimeIndex) -> pd.Series:
    """Project a daily series onto hourly bars under the alignment contract:
    value for session date D is visible from D+1 00:00 UTC, forward-filled.
    Bars before the first available value get NaN."""
    avail = daily.copy()
    avail.index = avail.index.normalize() + pd.Timedelta(days=1)
    avail = avail[~avail.index.duplicated(keep="last")].sort_index()
    return avail.reindex(hourly_index, method="ffill")


def sma_regime(daily: pd.Series, window: int, above: bool) -> pd.Series:
    """Boolean daily regime: close above (or below) its own window-day SMA.
    NaN during the SMA warm-up compares False — unknown regime is never ON."""
    sma = daily.rolling(window).mean()
    return (daily > sma) if above else (daily < sma)
