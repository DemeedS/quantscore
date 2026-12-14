"""Execution engine vs hand-computed truths.

Every expected number below is derived in the comments from the fill rules —
never from running the engine. Costs: fee 0.1%/side, slippage 0.05% on
market fills (entry, stop, eod), none on TP limit fills.
"""

import numpy as np
import pandas as pd
import pytest

from backtest import BacktestConfig, simulate
from backtest.stops import AtrStop, FixedPctStop, StructureStop
from quantscore import OrderBlock, Signal, TrendState

CFG = BacktestConfig(stop_method="fixed_pct", fixed_pct=0.025)
FREE = BacktestConfig(stop_method="fixed_pct", fixed_pct=0.025,
                      fee_rate=0.0, slippage_rate=0.0)


def make_df(bars):
    """bars: list of (open, high, low, close)."""
    idx = pd.date_range("2025-01-01", periods=len(bars), freq="1h", tz="UTC")
    o, h, l, c = zip(*bars)
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c,
                         "volume": 1.0}, index=idx, dtype=float)


def make_signal(ts, direction, tp_upper=106.0, tp_lower=94.0,
                confidence=5, ob=None):
    return Signal(
        timestamp=ts, direction=direction, entry=0.0,   # engine must NOT use .entry
        envelope_upper=tp_upper, envelope_lower=tp_lower,
        nearest_order_block=ob,
        trend_state=TrendState(swing="neutral", internal="neutral"),
        confidence_0_10=confidence, factors_fired=(),
    )


# A base tape: signal on bar 2, entry expected at bar 3's open (=100).
BASE = [
    (100, 101, 99, 100),     # 0
    (100, 101, 99, 100),     # 1
    (100, 100.5, 98, 98.5),  # 2  <- signal fires on this close
    (100, 102, 99, 101),     # 3  <- entry at open = 100
    (101, 103, 100, 102),    # 4
    (102, 107, 101, 105),    # 5  high 107 >= TP 106 -> TP fill
    (105, 106, 104, 105),    # 6
    (105, 106, 104, 105),    # 7
]


def test_long_tp_exact_pnl():
    df = make_df(BASE)
    [t] = simulate(df, [make_signal(df.index[2], "long")], CFG).trades
    # entry  = 100 * 1.0005            = 100.05        (next-bar open, slipped)
    # stop   = 100.05 * 0.975          = 97.54875      (fixed 2.5%)
    # exit   = 106                                      (TP limit, no slip)
    # gross  = 106 - 100.05            = 5.95 / unit
    # fees   = 0.001 * (100.05 + 106)  = 0.20605
    # net    = 5.95 - 0.20605          = 5.74395
    # risk   = 100.05 - 97.54875       = 2.50125
    assert t.entry_ts == df.index[3]
    assert t.exit_ts == df.index[5]
    assert t.exit_reason == "tp" and t.stop_source == "fixed_pct"
    assert not t.ambiguous_bar
    assert t.bars_held == 2
    assert t.entry_price == pytest.approx(100.05, rel=1e-12)
    assert t.stop_price == pytest.approx(97.54875, rel=1e-12)
    assert t.exit_price == 106.0
    assert t.gross_return == pytest.approx(5.95 / 100.05, rel=1e-12)
    assert t.net_return == pytest.approx(5.74395 / 100.05, rel=1e-12)
    assert t.r_multiple == pytest.approx(5.74395 / 2.50125, rel=1e-12)


def test_entry_is_next_bar_open_not_signal_close():
    df = make_df(BASE)
    [t] = simulate(df, [make_signal(df.index[2], "long")], FREE).trades
    assert t.entry_price == 100.0          # bar 3 open, NOT bar 2 close (98.5)


def test_long_stop_exact_pnl():
    bars = list(BASE)
    bars[4] = (99, 99.5, 97, 97.5)         # low 97 <= stop 97.54875
    df = make_df(bars)
    [t] = simulate(df, [make_signal(df.index[2], "long")], CFG).trades
    # exit  = 97.54875 * (1 - 0.0005)  = 97.54875 - 0.048774375 = 97.499975625
    # gross = 97.499975625 - 100.05    = -2.550024375
    # fees  = 0.001 * (100.05 + 97.499975625) = 0.197549975625
    # net   = -2.550024375 - 0.197549975625   = -2.747574350625
    assert t.exit_reason == "stop"
    assert t.exit_ts == df.index[4]
    assert t.exit_price == pytest.approx(97.54875 * 0.9995, rel=1e-12)
    assert t.net_return == pytest.approx(-2.747574350625 / 100.05, rel=1e-12)
    # a stop-out is about -1R (worse, by exactly the costs):
    assert t.r_multiple == pytest.approx(-2.747574350625 / 2.50125, rel=1e-12)


def test_gap_through_stop_fills_at_open():
    bars = list(BASE)
    bars[4] = (95, 96, 94, 95)             # opens BELOW the 97.54875 stop
    df = make_df(bars)
    [t] = simulate(df, [make_signal(df.index[2], "long")], CFG).trades
    assert t.exit_reason == "stop"
    assert t.exit_price == pytest.approx(95 * 0.9995, rel=1e-12)  # open, not stop


def test_ambiguous_bar_resolves_to_stop_first():
    bars = list(BASE)
    bars[4] = (100, 107, 97, 104)          # touches TP 106 AND stop 97.54875
    df = make_df(bars)
    [t] = simulate(df, [make_signal(df.index[2], "long")], CFG).trades
    assert t.exit_reason == "stop"         # worst case wins
    assert t.ambiguous_bar


def test_short_tp_exact_pnl():
    bars = list(BASE)
    bars[3] = (100, 101, 99, 100)
    bars[4] = (99, 100, 95, 96)
    bars[5] = (96, 97, 93, 94)             # low 93 <= TP 94
    df = make_df(bars)
    [t] = simulate(df, [make_signal(df.index[2], "short")], CFG).trades
    # entry = 100 * 0.9995 = 99.95; stop = 99.95 * 1.025 = 102.44875
    # exit  = 94 (TP limit); gross = 99.95 - 94 = 5.95
    # fees  = 0.001 * (99.95 + 94) = 0.19395 ; net = 5.75605
    assert t.exit_reason == "tp"
    assert t.entry_price == pytest.approx(99.95, rel=1e-12)
    assert t.net_return == pytest.approx(5.75605 / 99.95, rel=1e-12)


def test_end_of_data_forced_close():
    bars = BASE[:5]                        # nothing hit before the tape ends
    df = make_df(bars)
    [t] = simulate(df, [make_signal(df.index[2], "long")], CFG).trades
    assert t.exit_reason == "end_of_data"
    assert t.exit_ts == df.index[4]
    assert t.exit_price == pytest.approx(102 * 0.9995, rel=1e-12)  # last close, slipped


def test_signal_on_last_bar_is_skipped():
    df = make_df(BASE)
    res = simulate(df, [make_signal(df.index[-1], "long")], CFG)
    assert res.trades == []
    assert res.skipped[0].reason == "last_bar"


def test_signal_while_in_position_ignored_by_default():
    df = make_df(BASE)
    sigs = [make_signal(df.index[2], "long"),
            make_signal(df.index[3], "short")]   # fires while long is open
    res = simulate(df, sigs, CFG)
    assert len(res.trades) == 1 and res.trades[0].direction == "long"
    assert res.skipped[0].reason == "in_position"


def test_replace_policy_closes_and_flips():
    df = make_df(BASE)
    cfg = BacktestConfig(stop_method="fixed_pct", fixed_pct=0.025,
                         on_signal_while_open="replace",
                         fee_rate=0.0, slippage_rate=0.0)
    sigs = [make_signal(df.index[2], "long"),
            make_signal(df.index[3], "short", tp_lower=90.0)]
    res = simulate(df, sigs, cfg)
    assert [t.exit_reason for t in res.trades][0] == "replaced"
    assert res.trades[0].exit_ts == df.index[4]        # closed at next open...
    assert res.trades[1].entry_ts == df.index[4]       # ...where the short enters
    assert res.trades[0].exit_price == 101.0           # bar 4 open, zero costs


def test_min_confidence_filter():
    df = make_df(BASE)
    res = simulate(df, [make_signal(df.index[2], "long", confidence=3)],
                   BacktestConfig(stop_method="fixed_pct", min_confidence=6))
    assert res.trades == []
    assert res.skipped[0].reason == "below_min_confidence"


def test_zero_costs_net_equals_gross():
    df = make_df(BASE)
    [t] = simulate(df, [make_signal(df.index[2], "long")], FREE).trades
    assert t.net_return == t.gross_return
    assert t.entry_price == 100.0 and t.exit_price == 106.0


def test_fee_accounting_is_exactly_the_formula():
    df = make_df(BASE)
    [gross_t] = simulate(df, [make_signal(df.index[2], "long")], FREE).trades
    cfg = BacktestConfig(stop_method="fixed_pct", fixed_pct=0.025,
                         fee_rate=0.001, slippage_rate=0.0)
    [net_t] = simulate(df, [make_signal(df.index[2], "long")], cfg).trades
    fees = 0.001 * (net_t.entry_price + net_t.exit_price)
    assert (gross_t.gross_return - net_t.net_return) * net_t.entry_price \
        == pytest.approx(fees, rel=1e-12)


# ------------------------------------------------------------- stop rules ----

def test_structure_stop_uses_order_block_edge():
    df = make_df(BASE)
    ob = OrderBlock(top=99.5, btm=97.0, bar=1, direction=1, kind="internal")
    cfg = BacktestConfig(stop_method="structure")
    [t] = simulate(df, [make_signal(df.index[2], "long", ob=ob)], cfg).trades
    assert t.stop_price == 97.0
    assert t.stop_source == "structure"


def test_structure_without_ob_falls_back_and_is_tagged():
    stop, tag = StructureStop(fallback=AtrStop(multiple=2.0)).stop_price(
        make_signal(pd.Timestamp("2025-01-01"), "long", ob=None), 100.0, 1.5)
    assert stop == 100.0 - 2.0 * 1.5
    assert tag == "atr_fallback"


def test_structure_ob_on_wrong_side_falls_back():
    ob = OrderBlock(top=105.0, btm=103.0, bar=1, direction=1, kind="swing")
    stop, tag = StructureStop(fallback=AtrStop(multiple=2.0)).stop_price(
        make_signal(pd.Timestamp("2025-01-01"), "long", ob=ob), 100.0, 1.5)
    assert stop == 97.0 and tag == "atr_fallback"   # btm 103 > entry: unusable


def test_atr_stop_arithmetic():
    stop, tag = AtrStop(multiple=2.0).stop_price(
        make_signal(pd.Timestamp("2025-01-01"), "short"), 100.0, 3.0)
    assert stop == 106.0 and tag == "atr"


def test_atr_undefined_skips_trade_with_no_stop():
    df = make_df(BASE)                                 # 8 bars: ATR(200) is NaN
    res = simulate(df, [make_signal(df.index[2], "long")],
                   BacktestConfig(stop_method="atr"))
    assert res.trades == []
    assert res.skipped[0].reason == "no_stop"


def test_fixed_pct_stop_arithmetic():
    stop, tag = FixedPctStop(pct=0.02).stop_price(
        make_signal(pd.Timestamp("2025-01-01"), "long"), 200.0, np.nan)
    assert stop == pytest.approx(196.0, rel=1e-12) and tag == "fixed_pct"
