"""Cleaning gate + gap detection + window resolution (pure, no network)."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from data.base import CANONICAL_COLUMNS, DataGapError, check_gaps, clean, gap_report
from data.config import DataConfig, bar_delta


def _raw(n=10, start="2025-01-01", freq="1h", tz="UTC"):
    idx = pd.date_range(start, periods=n, freq=freq, tz=tz)
    rng = np.random.default_rng(0)
    close = 100 + rng.standard_normal(n).cumsum()
    return pd.DataFrame(
        {
            "timestamp": idx,
            "Open": close + 0.1,
            "HIGH": close + 1,
            "low": close - 1,
            "Close": close,
            "Volume": rng.uniform(1, 5, n),
        }
    )


# ---------------------------------------------------------------- clean ----

def test_clean_canonical_shape():
    out = clean(_raw())
    assert list(out.columns) == CANONICAL_COLUMNS
    assert out.index.name == "timestamp"
    assert str(out.index.tz) == "UTC"
    assert (out.dtypes == "float64").all()


def test_clean_sorts_and_localizes():
    raw = _raw(tz=None).iloc[::-1]          # reversed order, naive timestamps
    out = clean(raw)
    assert out.index.is_monotonic_increasing
    assert str(out.index.tz) == "UTC"


def test_clean_converts_nonutc_to_utc():
    raw = _raw(tz="US/Eastern")
    out = clean(raw)
    # 00:00 Eastern on 2025-01-01 is 05:00 UTC
    assert out.index[0] == pd.Timestamp("2025-01-01 05:00", tz="UTC")


def test_clean_dedup_keeps_last():
    raw = _raw(4)
    dup = raw.iloc[[2]].copy()
    dup["Close"] = 999.0                    # corrected candle arrives later
    out = clean(pd.concat([raw, dup], ignore_index=True))
    assert len(out) == 4
    assert out["close"].iloc[2] == 999.0


def test_clean_accepts_datetime_index():
    raw = _raw().set_index("timestamp")
    assert len(clean(raw)) == 10


def test_clean_missing_column_raises():
    with pytest.raises(ValueError, match="volume"):
        clean(_raw().drop(columns=["Volume"]))


def test_clean_drops_extra_columns():
    raw = _raw()
    raw["trade_count"] = 7
    assert list(clean(raw).columns) == CANONICAL_COLUMNS


# ----------------------------------------------------------------- gaps ----

def test_gap_report_perfect_grid():
    rep = gap_report(clean(_raw(50)), "1h")
    assert rep.missing == 0 and rep.fraction == 0.0 and rep.gaps == ()


def test_gap_report_counts_runs():
    df = clean(_raw(50))
    # one 2-bar run (bars 10,11) and one isolated hole (bar 30)
    df = df.drop(index=[df.index[10], df.index[11], df.index[30]])
    rep = gap_report(df, "1h")
    assert rep.expected == 50
    assert rep.missing == 3
    assert len(rep.gaps) == 2
    assert rep.gaps[0] == pd.Timestamp("2025-01-01 10:00", tz="UTC")


def test_check_gaps_within_tolerance_passes():
    df = clean(_raw(200)).drop(index=[pd.Timestamp("2025-01-01 10:00", tz="UTC")])
    rep = check_gaps(df, "1h", max_gap_fraction=0.01)   # 1/200 = 0.5% < 1%
    assert rep.missing == 1


def test_check_gaps_above_tolerance_raises():
    df = clean(_raw(100))
    df = df.drop(index=list(df.index[40:45]))            # 5% missing
    with pytest.raises(DataGapError):
        check_gaps(df, "1h", max_gap_fraction=0.01)


# --------------------------------------------------------------- window ----

def test_resolve_window_snaps_and_pads_warmup():
    cfg = DataConfig(
        start=datetime(2025, 3, 1, tzinfo=timezone.utc),
        end=datetime(2025, 6, 1, 14, 37, tzinfo=timezone.utc),  # mid-bar
        warmup_bars=1100,
    )
    fetch_start, analysis_start, end = cfg.resolve_window()
    assert end == datetime(2025, 6, 1, 14, 0, tzinfo=timezone.utc)  # snapped down
    assert analysis_start == datetime(2025, 3, 1, tzinfo=timezone.utc)
    assert analysis_start - fetch_start == timedelta(hours=1100)


def test_resolve_window_defaults_to_two_years():
    fetch_start, analysis_start, end = DataConfig().resolve_window()
    assert end - analysis_start == timedelta(days=730)
    assert end <= datetime.now(timezone.utc)


def test_resolve_window_naive_treated_as_utc():
    cfg = DataConfig(start=datetime(2025, 1, 1), end=datetime(2025, 2, 1))
    _, analysis_start, end = cfg.resolve_window()
    assert analysis_start.tzinfo == timezone.utc and end.tzinfo == timezone.utc


def test_resolve_window_start_after_end_raises():
    cfg = DataConfig(start=datetime(2025, 2, 1), end=datetime(2025, 1, 1))
    with pytest.raises(ValueError):
        cfg.resolve_window()


def test_bar_delta_rejects_unknown_timeframe():
    with pytest.raises(ValueError, match="unsupported timeframe"):
        bar_delta("7h")
