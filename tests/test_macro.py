"""Macro alignment vs hand-derived truths — the daily->hourly projection is
the one place Test B could leak the future, so it gets the same treatment as
the engine: expected values derived in comments, never from the code."""

import pandas as pd

from data.macro import daily_to_hourly, sma_regime


def _daily(values: dict) -> pd.Series:
    idx = pd.DatetimeIndex([pd.Timestamp(d, tz="UTC") for d in values])
    return pd.Series(list(values.values()), index=idx, name="close")


def test_daily_close_visible_only_from_next_utc_midnight():
    # Friday 2025-01-03 close=1.0; Monday 2025-01-06 close=2.0 (no weekend rows).
    daily = _daily({"2025-01-03": 1.0, "2025-01-06": 2.0})
    hours = pd.date_range("2025-01-03 00:00", "2025-01-07 23:00",
                          freq="1h", tz="UTC")
    aligned = daily_to_hourly(daily, hours)
    get = lambda ts: aligned[pd.Timestamp(ts, tz="UTC")]
    # All of Friday itself: the Friday close does NOT exist yet.
    assert pd.isna(get("2025-01-03 23:00"))
    # Saturday 00:00 (D+1) onward: Friday's value, carried through the weekend
    # and through Monday's whole session (Monday's own close not yet visible).
    assert get("2025-01-04 00:00") == 1.0
    assert get("2025-01-05 12:00") == 1.0
    assert get("2025-01-06 23:00") == 1.0
    # Tuesday 00:00: Monday's close appears.
    assert get("2025-01-07 00:00") == 2.0
    assert get("2025-01-07 23:00") == 2.0


def test_sma_regime_hand_check():
    daily = _daily({"2025-01-01": 1.0, "2025-01-02": 2.0,
                    "2025-01-03": 3.0, "2025-01-06": 2.0})
    # SMA(2): [nan, 1.5, 2.5, 2.5]; close>SMA: [F(nan), T, T, F]
    above = sma_regime(daily, 2, above=True)
    assert list(above) == [False, True, True, False]
    # close<SMA mirrors, with the nan row still False (unknown is never ON)
    below = sma_regime(daily, 2, above=False)
    assert list(below) == [False, False, False, True]
