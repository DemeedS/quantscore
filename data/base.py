"""DataSource interface + the shared cleaning gate.

Every source returns whatever its API gives it; `clean()` is the single
choke-point that turns that into the pipeline's canonical frame:

    index:   tz-aware UTC DatetimeIndex named 'timestamp' (bar OPEN time)
    columns: open, high, low, close, volume  (float64)
    order:   ascending, no duplicate timestamps

Gap policy (agreed 2026-07-04): gaps are DETECTED and logged, never filled —
a fabricated candle could fabricate a signal. If more than `max_gap_fraction`
of the expected bars are missing, `DataGapError` aborts the run.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from .config import bar_delta

logger = logging.getLogger("data")

CANONICAL_COLUMNS = ["open", "high", "low", "close", "volume"]


class DataGapError(RuntimeError):
    """Raised when missing bars exceed the configured tolerance."""


@dataclass(frozen=True)
class GapReport:
    expected: int                      # bars expected between first and last
    missing: int
    fraction: float
    gaps: tuple[pd.Timestamp, ...]     # first missing timestamp of each gap run

    def __str__(self) -> str:
        return f"{self.missing}/{self.expected} bars missing ({self.fraction:.3%})"


class DataSource(ABC):
    """A source fetches raw bars; the pipeline cleans and gap-checks them."""

    name: str = "abstract"

    @abstractmethod
    def fetch(self, symbol: str, timeframe: str,
              start: datetime, end: datetime) -> pd.DataFrame:
        """Return bars covering [start, end) in any reasonable raw shape:
        a 'timestamp' column or DatetimeIndex plus OHLCV columns
        (case-insensitive). Cleaning is NOT this method's job."""


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize a raw source frame to the canonical schema (see module doc)."""
    df = df.copy()

    # -- timestamp: accept a column or an existing DatetimeIndex ------------
    cols = {c.lower(): c for c in df.columns}
    if "timestamp" in cols:
        ts = pd.to_datetime(df[cols["timestamp"]], utc=True)
        df = df.drop(columns=[cols["timestamp"]])
        df.index = ts
    elif isinstance(df.index, pd.DatetimeIndex):
        df.index = (df.index.tz_localize("UTC") if df.index.tz is None
                    else df.index.tz_convert("UTC"))
    else:
        raise ValueError("raw frame needs a 'timestamp' column or a DatetimeIndex")
    df.index.name = "timestamp"

    # -- columns -------------------------------------------------------------
    cols = {c.lower(): c for c in df.columns}
    missing = [c for c in CANONICAL_COLUMNS if c not in cols]
    if missing:
        raise ValueError(f"raw frame is missing columns: {missing}")
    df = df[[cols[c] for c in CANONICAL_COLUMNS]]
    df.columns = CANONICAL_COLUMNS
    df = df.astype("float64")

    # -- order + dedup (keep the LAST occurrence: a refetched candle is the
    # exchange's corrected version) -------------------------------------------
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df


def gap_report(df: pd.DataFrame, timeframe: str) -> GapReport:
    """Compare the index against a perfect grid between its first and last bar."""
    if len(df) < 2:
        return GapReport(expected=len(df), missing=0, fraction=0.0, gaps=())
    freq = bar_delta(timeframe)
    expected_index = pd.date_range(df.index[0], df.index[-1], freq=freq, tz="UTC")
    missing_ts = expected_index.difference(df.index)
    # Collapse consecutive missing bars into runs; report each run's start.
    runs: list[pd.Timestamp] = []
    prev = None
    for ts in missing_ts:
        if prev is None or ts - prev != freq:
            runs.append(ts)
        prev = ts
    return GapReport(
        expected=len(expected_index),
        missing=len(missing_ts),
        fraction=len(missing_ts) / len(expected_index),
        gaps=tuple(runs),
    )


def check_gaps(df: pd.DataFrame, timeframe: str, max_gap_fraction: float) -> GapReport:
    """Log any gaps; raise DataGapError above the tolerance. Never fills."""
    report = gap_report(df, timeframe)
    if report.missing:
        for ts in report.gaps[:20]:
            logger.warning("data gap starting at %s", ts)
        if len(report.gaps) > 20:
            logger.warning("... and %d more gap runs", len(report.gaps) - 20)
        logger.warning("gap summary: %s", report)
    if report.fraction > max_gap_fraction:
        raise DataGapError(
            f"{report} exceeds max_gap_fraction={max_gap_fraction:.3%}; "
            "refusing to run signals on this data"
        )
    return report
