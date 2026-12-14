"""Trend-veto regimes vs hand-derived truths, veto semantics, causality.

Expected values are derived by hand in comments, never from the code. Small
windows are used ONLY to make the arithmetic checkable by eye — the runs use
the registered defaults, whose causality is pinned separately below.
"""

import numpy as np
import pandas as pd

from backtest.trendfilter import (trend_ma_slope, trend_price_ma,
                                  veto_by_series, veto_by_structure)
from quantscore.signals import Signal, TrendState


def _series(values) -> pd.Series:
    idx = pd.date_range("2025-01-01", periods=len(values), freq="1h", tz="UTC")
    return pd.Series(values, index=idx, dtype=float)


def _sig(ts, direction, swing="neutral") -> Signal:
    return Signal(timestamp=ts, direction=direction, entry=100.0,
                  envelope_upper=110.0, envelope_lower=90.0,
                  nearest_order_block=None,
                  trend_state=TrendState(swing=swing, internal="neutral"),
                  confidence_0_10=5, factors_fired=())


def test_ma_slope_hand_check():
    close = _series([1, 2, 3, 2, 1])
    # SMA(2):        [nan, 1.5, 2.5, 2.5, 1.5]
    # shift(1):      [nan, nan, 1.5, 2.5, 2.5]
    # t0,t1 unknown->0; t2: 2.5>1.5 -> +1; t3: 2.5==2.5 tie -> 0; t4: 1.5<2.5 -> -1
    assert list(trend_ma_slope(close, window=2, lag=1)) == [0, 0, 1, 0, -1]


def test_price_ma_hand_check():
    close = _series([1, 2, 3, 2, 1])
    # SMA(2): [nan, 1.5, 2.5, 2.5, 1.5]
    # t0 unknown->0; t1: 2>1.5 -> +1; t2: 3>2.5 -> +1; t3: 2<2.5 -> -1; t4: 1<1.5 -> -1
    assert list(trend_price_ma(close, window=2)) == [0, 1, 1, -1, -1]


def test_veto_by_series_alignment_and_unknown():
    trend = _series([1, -1, 0])
    ts = trend.index
    signals = [_sig(ts[0], "long"), _sig(ts[0], "short"),   # up: long only
               _sig(ts[1], "long"), _sig(ts[1], "short"),   # down: short only
               _sig(ts[2], "long"), _sig(ts[2], "short")]   # unknown: neither
    kept = veto_by_series(signals, trend)
    assert [(s.timestamp, s.direction) for s in kept] == [
        (ts[0], "long"), (ts[1], "short")]


def test_veto_by_structure_alignment_and_neutral():
    ts = pd.Timestamp("2025-01-01", tz="UTC")
    signals = [_sig(ts, "long", "bullish"), _sig(ts, "short", "bullish"),
               _sig(ts, "long", "bearish"), _sig(ts, "short", "bearish"),
               _sig(ts, "long", "neutral"), _sig(ts, "short", "neutral")]
    kept = veto_by_structure(signals)
    assert [(s.direction, s.trend_state.swing) for s in kept] == [
        ("long", "bullish"), ("short", "bearish")]


def test_regimes_are_causal_under_truncation():
    # At the registered windows: the value at bar t must be identical whether
    # or not any bar after t exists.
    rng = np.random.default_rng(7)
    close = _series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 5000))))
    t = 4900
    for fn in (trend_ma_slope, trend_price_ma):
        full = fn(close)
        truncated = fn(close.iloc[:t + 1])
        assert full.iloc[t] == truncated.iloc[t]
