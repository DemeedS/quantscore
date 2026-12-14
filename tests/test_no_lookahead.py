"""No-lookahead / non-repainting proof.

The signal at bar t computed on data truncated at t must be IDENTICAL to the
signal at bar t computed on the full series — bands, direction, confidence,
factors, everything. This holds for every bar, not just samples, and the
comparison is exact (same arithmetic on identical prefixes must be bitwise
equal). If this test ever fails, the port has lookahead and must be fixed —
never loosen this test.
"""

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from quantscore.config import EnvelopeConfig, QuantScoreConfig, ScoreConfig, SMCConfig
from quantscore.signals import analyze, latest_signal

# Shrunk windows so the 400-bar synthetic series produces plenty of signals;
# causality does not depend on window sizes.
CFG = QuantScoreConfig(
    envelope=EnvelopeConfig(bandwidth=4.0, window=40, mae_window=40, mult=2.0),
    smc=SMCConfig(swing_length=10, internal_length=4, atr_window=20),
    score=ScoreConfig(vol_atr_window=5, vol_avg_window=20, liquidity_lookback=50),
)


def make_df(n=400, seed=42):
    rng = np.random.default_rng(seed)
    steps = rng.normal(0, 1.0, n)
    close = 100 + np.cumsum(steps)
    spread = np.abs(rng.normal(0.5, 0.3, n)) + 0.1
    high = np.maximum(close, np.roll(close, 1)) + spread
    low = np.minimum(close, np.roll(close, 1)) - spread
    open_ = np.roll(close, 1)
    open_[0], high[0], low[0] = close[0], close[0] + spread[0], close[0] - spread[0]
    idx = pd.date_range("2025-01-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=idx)


@pytest.fixture(scope="module")
def df():
    return make_df()


@pytest.fixture(scope="module")
def full(df):
    return analyze(df, CFG)


def test_synthetic_series_actually_produces_signals(full):
    # Guard against a vacuous pass: both directions must occur.
    dirs = {s.direction for s in full.signals}
    assert dirs == {"long", "short"}, f"weak fixture, only got {dirs}"


@pytest.mark.parametrize("cut", [60, 150, 250, 320, 399, 400])
def test_truncated_frame_identical_to_full_prefix(df, full, cut):
    trunc = analyze(df.iloc[:cut], CFG)
    pdt.assert_frame_equal(trunc.frame, full.frame.iloc[:cut], check_exact=True)


def test_every_signal_identical_under_truncation(df, full):
    # For EVERY signal bar t, rerun on data ending at t: the signal must match
    # field for field (dataclass equality covers factors and nearest OB).
    ts_to_signal = {s.timestamp: s for s in full.signals}
    assert ts_to_signal
    for ts, expected in ts_to_signal.items():
        pos = df.index.get_loc(ts)
        got = latest_signal(df.iloc[: pos + 1], CFG)
        assert got == expected, f"signal at {ts} repaints"


def test_latest_signal_flat_on_non_cross_bar(df, full):
    flat_positions = np.flatnonzero(full.frame["direction"].to_numpy() == 0)
    pos = int(flat_positions[-1])
    sig = latest_signal(df.iloc[: pos + 1], CFG)
    assert sig.direction == "flat"
    assert sig.confidence_0_10 == 0 and sig.factors_fired == ()
