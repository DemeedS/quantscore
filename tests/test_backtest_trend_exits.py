"""Trend-following exit modes vs hand-computed truths (Test A engine support).

Same discipline as test_backtest_engine.py: every expected number is derived
in comments from the fill rules, never from running the engine. The trailing
tests need a real ATR, so their tapes carry a 210-bar flat warm-up in which
every bar spans exactly 2.0 (high 101, low 99): TR = 2 for every bar, the
SMA seed is 2, and Wilder smoothing of a constant is that constant — so
ATR(200) at the signal bar is exactly 2.0 by construction.
"""

import math

import numpy as np
import pandas as pd
import pytest

from backtest import BacktestConfig, simulate
from quantscore import Signal, TrendState

FREE = {"fee_rate": 0.0, "slippage_rate": 0.0}


def make_df(bars):
    idx = pd.date_range("2025-01-01", periods=len(bars), freq="1h", tz="UTC")
    o, h, l, c = zip(*bars)
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c,
                         "volume": 1.0}, index=idx, dtype=float)


def make_signal(ts, direction="long", tp_upper=106.0, tp_lower=94.0):
    return Signal(timestamp=ts, direction=direction, entry=0.0,
                  envelope_upper=tp_upper, envelope_lower=tp_lower,
                  nearest_order_block=None,
                  trend_state=TrendState(swing="neutral", internal="neutral"),
                  confidence_0_10=5, factors_fired=())


WARMUP = [(100, 101, 99, 100)] * 210     # ATR(200) == 2.0 exactly after bar 199
# The trailing tapes reuse the warm-up bar AS the signal bar (its TR must
# also be 2.0 — ATR at the signal bar includes that bar's own true range; the
# engine takes direction from the Signal object, not the bar's shape).


# -- tp_mode='r_multiple' ----------------------------------------------------

def test_r_multiple_tp_exact_fill_and_rr():
    # signal bar 2, entry bar 3 open = 100 (free costs), stop 2.5% -> 97.5,
    # risk = 2.5, tp_r=2 -> TP = 100 + 2*2.5 = 105; bar 5 high 107 >= 105.
    bars = [(100, 101, 99, 100), (100, 101, 99, 100), (100, 100.5, 98, 98.5),
            (100, 102, 99, 101), (101, 103, 100, 102), (102, 107, 101, 105),
            (105, 106, 104, 105)]
    df = make_df(bars)
    cfg = BacktestConfig(stop_method="fixed_pct", fixed_pct=0.025,
                         tp_mode="r_multiple", tp_r=2.0, **FREE)
    [t] = simulate(df, [make_signal(df.index[2])], cfg).trades
    assert t.exit_reason == "tp"
    assert t.tp_price == pytest.approx(105.0, rel=1e-12)
    assert t.exit_price == pytest.approx(105.0, rel=1e-12)
    assert t.net_return == pytest.approx(5.0 / 100.0, rel=1e-12)
    assert t.r_multiple == pytest.approx(2.0, rel=1e-12)   # by construction
    assert t.rr == pytest.approx(2.0, rel=1e-12)           # rr == tp_r always


def test_tp_mode_none_never_takes_profit():
    # Same tape, huge rally: without a target the trade must ride to
    # end_of_data, not exit at any band or R level.
    bars = [(100, 101, 99, 100), (100, 101, 99, 100), (100, 100.5, 98, 98.5),
            (100, 102, 99, 101), (101, 200, 100, 190), (190, 250, 185, 240)]
    df = make_df(bars)
    cfg = BacktestConfig(stop_method="fixed_pct", fixed_pct=0.025,
                         tp_mode="none", **FREE)
    [t] = simulate(df, [make_signal(df.index[2])], cfg).trades
    assert t.exit_reason == "end_of_data"
    assert t.exit_price == pytest.approx(240.0, rel=1e-12)
    assert math.isnan(t.tp_price) and math.isnan(t.rr)


# -- trailing stop -----------------------------------------------------------

def test_trailing_stop_ratchets_next_bar_and_tags_trail():
    # ATR at the signal bar = 2.0 (warm-up construction), k=1 -> trail
    # distance 2.0. Signal on bar 209, entry bar 210 open = 100, initial
    # stop 2.5% = 97.5.
    #   bar 210 (entry): high 104 -> close: stop ratchets to 104-2 = 102
    #     (102 > 97.5), effective NEXT bar; low 99.5 > 97.5, no exit.
    #   bar 211: opens 103 (> 102, no gap-stop), low 101.5 <= 102 -> stop
    #     fill at 102, reason 'trail'. Profit: 102 - 100 = +2 despite never
    #     touching a target.
    bars = WARMUP[:209] + [(100, 101, 99, 100),             # 209: signal bar
                           (100, 104, 99.5, 103.5),         # 210: entry
                           (103, 103.5, 101.5, 102.5)]      # 211: trail hit
    df = make_df(bars)
    cfg = BacktestConfig(stop_method="fixed_pct", fixed_pct=0.025,
                         tp_mode="none", trail_atr_mult=1.0, **FREE)
    [t] = simulate(df, [make_signal(df.index[209])], cfg).trades
    assert t.exit_reason == "trail"
    assert t.exit_ts == df.index[211]
    assert t.exit_price == pytest.approx(102.0, rel=1e-12)
    assert t.stop_price == pytest.approx(97.5, rel=1e-12)   # INITIAL stop kept
    assert t.net_return == pytest.approx(2.0 / 100.0, rel=1e-12)


def test_trailing_stop_is_not_hit_on_its_own_trigger_bar():
    # Same tape but bar 210's low (99.5) is ABOVE the initial stop and BELOW
    # the would-be trailed level (102): the ratchet decided at 210's close
    # must NOT apply to 210 itself — no exit on the entry bar.
    bars = WARMUP[:209] + [(100, 101, 99, 100),
                           (100, 104, 99.5, 103.5),
                           (103, 110, 102.5, 109)]          # 211: rallies on
    df = make_df(bars)
    cfg = BacktestConfig(stop_method="fixed_pct", fixed_pct=0.025,
                         tp_mode="none", trail_atr_mult=1.0, **FREE)
    [t] = simulate(df, [make_signal(df.index[209])], cfg).trades
    # bar 211 close: trail to max(102, 110-2=108); data ends -> eod at 109.
    assert t.exit_reason == "end_of_data"
    assert t.exit_price == pytest.approx(109.0, rel=1e-12)


def test_trailing_stop_short_side_mirror():
    # Short: entry 100, initial stop 102.5, ATR 2, k=1.
    #   bar 210: low 96 -> stop ratchets DOWN to 96+2 = 98 at close.
    #   bar 211: high 98.5 >= 98 -> trail fill at 98; profit 100-98 = +2.
    bars = WARMUP[:209] + [(100, 101, 99, 100),             # 209: signal bar
                           (100, 100.5, 96, 96.5),          # 210: entry
                           (97, 98.5, 96.5, 98)]            # 211: trail hit
    df = make_df(bars)
    cfg = BacktestConfig(stop_method="fixed_pct", fixed_pct=0.025,
                         tp_mode="none", trail_atr_mult=1.0, **FREE)
    [t] = simulate(df, [make_signal(df.index[209], "short")], cfg).trades
    assert t.exit_reason == "trail"
    assert t.exit_price == pytest.approx(98.0, rel=1e-12)
    assert t.net_return == pytest.approx(2.0 / 100.0, rel=1e-12)


# -- replace_opposite --------------------------------------------------------

def test_replace_opposite_ignores_same_direction_reverses_on_opposite():
    bars = [(100, 101, 99, 100), (100, 101, 99, 100), (100, 100.5, 98, 98.5),
            (100, 101, 99, 100.5),      # 3: entry long @ 100
            (100, 101, 99, 100),        # 4: same-direction signal -> ignored
            (100, 101, 99, 100),        # 5: (its would-be entry bar)
            (101, 102, 100, 101.5),     # 6: OPPOSITE signal on this bar
            (101, 102, 100, 101),       # 7: long closed @ open 101, short in
            (101, 102, 100, 101)]
    df = make_df(bars)
    sigs = [make_signal(df.index[2], "long"),
            make_signal(df.index[4], "long"),          # same direction
            make_signal(df.index[6], "short")]         # opposite
    cfg = BacktestConfig(stop_method="fixed_pct", fixed_pct=0.025,
                         tp_mode="none", on_signal_while_open="replace_opposite",
                         **FREE)
    res = simulate(df, sigs, cfg)
    assert [k.reason for k in res.skipped] == ["in_position"]
    assert len(res.trades) == 2
    first, second = res.trades
    assert first.direction == "long" and first.exit_reason == "replaced"
    assert first.exit_ts == df.index[7]
    assert first.exit_price == pytest.approx(101.0, rel=1e-12)
    assert first.net_return == pytest.approx(1.0 / 100.0, rel=1e-12)
    assert second.direction == "short"
    assert second.entry_ts == df.index[7]
    assert second.entry_price == pytest.approx(101.0, rel=1e-12)


# -- config validation -------------------------------------------------------

def test_invalid_combinations_rejected():
    with pytest.raises(ValueError):
        BacktestConfig(tp_mode="bogus")
    with pytest.raises(ValueError):
        BacktestConfig(trail_atr_mult=-1.0)
    with pytest.raises(ValueError):
        BacktestConfig(tp_mode="none", min_rr=2.0)   # rr needs a target
    with pytest.raises(ValueError):
        BacktestConfig(on_signal_while_open="flip")
