"""Time-stop and break-even exits vs hand-computed truths.

Costs where enabled: fee 0.1%/side, slippage 0.05% on market fills.
Every expected number is derived in comments from the fill rules, never from
running the engine.
"""

import pytest

from backtest import BacktestConfig, simulate
from tests.test_backtest_engine import make_df, make_signal

# A tape that never touches TP (106) or the 2.5% stop after entry at 100:
# signal on bar 2, entry at bar 3's open.
FLAT = [
    (100, 101, 99, 100),     # 0
    (100, 101, 99, 100),     # 1
    (100, 100.5, 98.2, 99),  # 2  <- signal bar
    (100, 101, 99, 100),     # 3  <- entry at open = 100
    (100, 101, 99, 100),     # 4
    (100, 101, 99, 100),     # 5
    (100, 101, 99, 100),     # 6
    (100, 101, 99, 100),     # 7
]

TIME3 = BacktestConfig(stop_method="fixed_pct", fixed_pct=0.025,
                       time_stop_bars=3)
BE_FREE = BacktestConfig(stop_method="fixed_pct", fixed_pct=0.025,
                         fee_rate=0.0, slippage_rate=0.0,
                         breakeven=True, breakeven_trigger_r=1.0)


# ------------------------------------------------------------- time stop ----

def test_time_stop_fires_at_exactly_bar_n():
    df = make_df(FLAT)
    [t] = simulate(df, [make_signal(df.index[2], "long")], TIME3).trades
    # entry bar 3, N=3 -> bars 3,4,5 of opportunity; exit at bar 5 CLOSE.
    # entry = 100 * 1.0005            = 100.05
    # exit  = 100 * (1 - 0.0005)      = 99.95     (market at close, slipped)
    # gross = 99.95 - 100.05          = -0.10
    # fees  = 0.001 * (100.05+99.95)  = 0.20
    # net   = -0.30
    assert t.exit_reason == "time"
    assert t.exit_ts == df.index[5]
    assert t.bars_held == 2
    assert t.exit_price == pytest.approx(99.95, rel=1e-12)
    assert t.net_return == pytest.approx(-0.30 / 100.05, rel=1e-12)
    assert not t.be_armed


def test_no_time_stop_runs_to_end_of_data():
    df = make_df(FLAT)
    cfg = BacktestConfig(stop_method="fixed_pct", fixed_pct=0.025)  # time off
    [t] = simulate(df, [make_signal(df.index[2], "long")], cfg).trades
    assert t.exit_reason == "end_of_data"
    assert t.exit_ts == df.index[7]


def test_tp_on_deadline_bar_beats_time_stop():
    bars = list(FLAT)
    bars[5] = (100, 107, 99, 105)          # TP 106 touched intrabar on deadline
    df = make_df(bars)
    [t] = simulate(df, [make_signal(df.index[2], "long")], TIME3).trades
    assert t.exit_reason == "tp"           # intrabar exits precede the close
    assert t.exit_price == 106.0


def test_time_stop_short_side():
    df = make_df(FLAT)
    [t] = simulate(df, [make_signal(df.index[2], "short")], TIME3).trades
    # short entry = 100 * 0.9995 = 99.95; exit = 100 * 1.0005 = 100.05
    assert t.exit_reason == "time"
    assert t.exit_price == pytest.approx(100.05, rel=1e-12)


def test_time_stop_config_validation():
    with pytest.raises(ValueError, match="time_stop_bars"):
        BacktestConfig(time_stop_bars=0)
    with pytest.raises(ValueError, match="breakeven_trigger_r"):
        BacktestConfig(breakeven_trigger_r=0.0)


# ------------------------------------------------------------ break-even ----

# Zero-cost entry = 100, stop = 97.5, risk = 2.5, +1R trigger = 102.5.
BE_TAPE = [
    (100, 101, 99, 100),         # 0
    (100, 101, 99, 100),         # 1
    (100, 100.5, 98.2, 99),      # 2  <- signal bar
    (100, 101, 99, 100),         # 3  <- entry at open = 100; no trigger
    (100, 102.6, 99.5, 102),     # 4  trigger touched (102.6 >= 102.5) AND
                                 #    same-bar dip below entry (99.5): must NOT
                                 #    exit — the moved stop is next-bar effective
    (102, 102.5, 99, 100),       # 5  low 99 <= moved stop 100 -> breakeven exit
    (100, 101, 97, 97.4),        # 6  low 97 <= 97.5: the un-moved stop's fate
    (100, 101, 99, 100),         # 7
]


def test_breakeven_dip_closes_at_entry_next_bar():
    df = make_df(BE_TAPE)
    [t] = simulate(df, [make_signal(df.index[2], "long")], BE_FREE).trades
    assert t.exit_reason == "breakeven"
    assert t.exit_ts == df.index[5]        # NOT bar 4: same-bar move is deferred
    assert t.exit_price == 100.0           # entry, zero costs
    assert t.net_return == 0.0
    assert t.r_multiple == 0.0
    assert t.be_armed
    assert t.stop_price == 97.5            # Trade records the INITIAL stop


def test_without_breakeven_same_tape_takes_the_full_stop():
    df = make_df(BE_TAPE)
    cfg = BacktestConfig(stop_method="fixed_pct", fixed_pct=0.025,
                         fee_rate=0.0, slippage_rate=0.0)   # BE off
    [t] = simulate(df, [make_signal(df.index[2], "long")], cfg).trades
    # bar 5 low 99 > 97.5 survives; bar 6 low 97 <= 97.5 -> full -1R stop
    assert t.exit_reason == "stop"
    assert t.exit_ts == df.index[6]
    assert t.exit_price == pytest.approx(97.5, rel=1e-12)
    assert t.r_multiple == pytest.approx(-1.0, rel=1e-12)
    assert not t.be_armed


def test_breakeven_with_costs_is_small_loss():
    df = make_df(BE_TAPE)
    cfg = BacktestConfig(stop_method="fixed_pct", fixed_pct=0.025,
                         breakeven=True)   # default costs on
    [t] = simulate(df, [make_signal(df.index[2], "long")], cfg).trades
    assert t.exit_reason == "breakeven"
    # entry 100.05; moved stop = entry; exit = 100.05 * 0.9995
    # gross = -100.05 * 0.0005; fees = 0.001 * (100.05 + 100.05*0.9995)
    entry = 100.05
    exit_ = entry * 0.9995
    net = (exit_ - entry) - 0.001 * (entry + exit_)
    assert t.net_return == pytest.approx(net / entry, rel=1e-12)
    assert -0.01 < t.net_return < 0        # "small loss", per Roman's intent


def test_gap_through_breakeven_stop_fills_at_open():
    bars = list(BE_TAPE)
    bars[5] = (98, 99, 97.6, 98)           # opens below the moved stop (100)
    df = make_df(bars)
    [t] = simulate(df, [make_signal(df.index[2], "long")], BE_FREE).trades
    assert t.exit_reason == "breakeven"
    assert t.exit_price == 98.0            # the open, not the stop level


def test_breakeven_then_tp_still_wins():
    bars = list(BE_TAPE)
    bars[5] = (102, 107, 101, 106)         # TP 106 hit after arming; no dip
    df = make_df(bars)
    [t] = simulate(df, [make_signal(df.index[2], "long")], BE_FREE).trades
    assert t.exit_reason == "tp"
    assert t.be_armed                      # armed on the way, exited at target


# ----------------------------------------------------------------- matrix ----

def test_build_configs_full_matrix():
    from run_exits import build_configs

    configs = build_configs()
    assert len(configs) == 32              # 4 stops x (off + t6) x (off + 3 rr)
    ids = [cid for cid, _ in configs]
    assert len(set(ids)) == 32             # unique ids
    for stop in ("fix1.5", "fix2.0", "atr", "struct"):
        assert stop in ids                 # plain baseline present per stop
    by_id = dict(configs)
    cfg = by_id["atr+t6+rr2"]
    assert cfg.time_stop_bars == 6 and cfg.min_rr == 2.0
    assert not cfg.breakeven               # BE axis off by default now
    assert by_id["fix1.5+rr1.5"].fixed_pct == 0.015
    assert by_id["fix1.5+rr1.5"].min_rr == 1.5
    assert by_id["fix2.0"].fixed_pct == 0.02
    assert by_id["fix2.0"].time_stop_bars is None
    assert by_id["fix2.0"].min_rr is None
