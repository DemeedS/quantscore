"""Configuration for the data pipeline.

One frozen dataclass describes a data request end-to-end: which source, which
market, which window. `start`/`end` bound the ANALYSIS window; the pipeline
itself fetches `warmup_bars` extra history before `start` so the envelope
(~998-bar warm-up) is already primed when the analysis window begins.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Bar duration per supported timeframe string (ccxt-style notation).
TIMEFRAME_DELTAS: dict[str, timedelta] = {
    "1m": timedelta(minutes=1),
    "5m": timedelta(minutes=5),
    "15m": timedelta(minutes=15),
    "30m": timedelta(minutes=30),
    "1h": timedelta(hours=1),
    "4h": timedelta(hours=4),
    "1d": timedelta(days=1),
}

DEFAULT_HISTORY = timedelta(days=730)  # ~2 years


def bar_delta(timeframe: str) -> timedelta:
    try:
        return TIMEFRAME_DELTAS[timeframe]
    except KeyError:
        raise ValueError(
            f"unsupported timeframe {timeframe!r}; known: {sorted(TIMEFRAME_DELTAS)}"
        ) from None


def _utc(dt: datetime) -> datetime:
    """Interpret naive datetimes as UTC; convert aware ones to UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


@dataclass(frozen=True)
class DataConfig:
    source: str = "alpaca"            # 'alpaca' | 'ccxt'
    symbol: str = "BTC/USD"           # source-native symbol notation
    exchange: str | None = None       # ccxt only (e.g. 'bybit'); no default on purpose
    timeframe: str = "1h"
    start: datetime | None = None     # analysis window start; default end - 2y
    end: datetime | None = None       # analysis window end; default now
    warmup_bars: int = 1100           # extra bars fetched BEFORE `start`
    max_gap_fraction: float = 0.01    # abort when > this fraction of bars missing
    cache_dir: Path = field(default_factory=lambda: Path("data/cache"))

    def resolve_window(self) -> tuple[datetime, datetime, datetime]:
        """Return (fetch_start, analysis_start, end), all tz-aware UTC.

        fetch_start = analysis_start - warmup_bars * bar_delta, snapped to a
        whole bar so cache keys and gap math stay aligned.
        """
        delta = bar_delta(self.timeframe)
        end = _utc(self.end) if self.end else datetime.now(timezone.utc)
        # Snap end down to a completed bar boundary: we only ever want closed candles.
        epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
        end = epoch + ((end - epoch) // delta) * delta
        analysis_start = _utc(self.start) if self.start else end - DEFAULT_HISTORY
        analysis_start = epoch + ((analysis_start - epoch) // delta) * delta
        if analysis_start >= end:
            raise ValueError(f"start ({analysis_start}) must be before end ({end})")
        fetch_start = analysis_start - self.warmup_bars * delta
        return fetch_start, analysis_start, end
