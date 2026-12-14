"""Walk-forward harness vs hand-computed truths.

The split/selection machinery is the last place lookahead could sneak into
the out-of-sample story, so these tests pin: (1) every train window strictly
precedes its test window and test windows tile without overlap; (2) config
selection is bitwise-blind to anything at or after test_start; (3) pooled
aggregation is plain arithmetic; (4) one split traced end-to-end by hand,
reusing the fill arithmetic already derived in test_backtest_engine.py.
"""

import numpy as np
import pandas as pd
import pytest

from backtest import BacktestConfig
from backtest.walkforward import (Split, build_matrix, make_splits,
                                  pooled_oos_trades, select_config,
                                  signals_between, walk_forward)
from backtest.engine import Trade
from backtest.metrics import summarize
from quantscore import Signal, TrendState

CFG_KW = {"stop_method": "fixed_pct", "fixed_pct": 0.025}


def make_df(bars, start="2025-01-01"):
    idx = pd.date_range(start, periods=len(bars), freq="1h", tz="UTC")
    o, h, l, c = zip(*bars)
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c,
                         "volume": 1.0}, index=idx, dtype=float)


def make_signal(ts, direction="long", tp_upper=106.0, tp_lower=94.0,
                confidence=5):
    return Signal(timestamp=ts, direction=direction, entry=0.0,
                  envelope_upper=tp_upper, envelope_lower=tp_lower,
                  nearest_order_block=None,
                  trend_state=TrendState(swing="neutral", internal="neutral"),
                  confidence_0_10=confidence, factors_fired=())


# Same 8-bar tape as test_backtest_engine.BASE: signal on bar 2, entry at
# bar 3's open (100), TP 106 touched on bar 5 (high 107).
BASE = [
    (100, 101, 99, 100),
    (100, 101, 99, 100),
    (100, 100.5, 98, 98.5),
    (100, 102, 99, 101),
    (101, 103, 100, 102),
    (102, 107, 101, 105),
    (105, 106, 104, 105),
    (105, 106, 104, 105),
]
FLAT = [(105, 106, 104, 105), (105, 106, 104, 105)]

# 20 bars: BASE in the train half (signal bar 2), BASE again in the test
# half (signal bar 12). Split: train [0, 10), test [10, 20).
TAPE = BASE + FLAT + BASE + FLAT


def two_way_setup():
    df = make_df(TAPE)
    split = Split(train_start=df.index[0], test_start=df.index[10],
                  test_end=df.index[19] + pd.Timedelta(hours=1))
    signals = [make_signal(df.index[2]), make_signal(df.index[12])]
    # 'win' TPs at 106; 'lose' has a 0.1% stop that bar 3's low (99) hits.
    configs = [("win", BacktestConfig(**CFG_KW)),
               ("lose", BacktestConfig(stop_method="fixed_pct",
                                       fixed_pct=0.001))]
    return df, split, signals, configs


# -- splits ------------------------------------------------------------------

def test_splits_train_precedes_test_and_tests_tile():
    first = pd.Timestamp("2020-01-01", tz="UTC")
    last = pd.Timestamp("2023-12-31", tz="UTC")
    splits = make_splits(first, last)
    # test_end(k) = first + 12mo + 3mo + 3k mo = 2021-04-01 + 3k mo; the last
    # k with test_end <= 2023-12-31 is k=10 (2023-10-01) -> 11 splits.
    assert len(splits) == 11
    for s in splits:
        assert s.train_start < s.test_start < s.test_end       # no lookahead
        assert s.test_start == s.train_start + pd.DateOffset(months=12)
        assert s.test_end == s.test_start + pd.DateOffset(months=3)
        assert s.test_end <= last
    for a, b in zip(splits, splits[1:]):
        assert b.test_start == a.test_end                      # tile, no overlap
        assert b.train_start == a.train_start + pd.DateOffset(months=3)


def test_signals_between_is_half_open():
    df = make_df(TAPE)
    sigs = [make_signal(ts) for ts in (df.index[0], df.index[9], df.index[10])]
    got = signals_between(sigs, df.index[0], df.index[10])
    assert [s.timestamp for s in got] == [df.index[0], df.index[9]]


# -- selection ---------------------------------------------------------------

def test_selection_is_blind_to_test_data():
    """Mutating every bar at/after test_start (x1000) must not change the
    selected config OR any number in its train summary."""
    df, split, signals, configs = two_way_setup()
    garbage = df.copy()
    garbage.iloc[10:] *= 1000.0
    clean_pick = select_config(df, signals, configs, split, min_trades=1)
    garbage_pick = select_config(garbage, signals, configs, split, min_trades=1)
    assert clean_pick[0] == garbage_pick[0] == "win"
    assert clean_pick[2] == garbage_pick[2]


def test_selection_prefers_higher_train_expectancy():
    df, split, signals, configs = two_way_setup()
    cid, _cfg, train = select_config(df, signals, configs, split, min_trades=1)
    assert cid == "win"
    assert train["n"] == 1 and train["expectancy"] > 0
    # order flipped -> same winner (selection is by value, not position)
    cid2, _, _ = select_config(df, signals, configs[::-1], split, min_trades=1)
    assert cid2 == "win"


def test_split_skipped_when_train_trades_below_minimum():
    df, split, signals, configs = two_way_setup()
    assert select_config(df, signals, configs, split, min_trades=5) is None
    [r] = walk_forward(df, signals, configs, [split], min_trades=5)
    assert r.config_id is None and r.trades == [] and r.test is None


# -- one split, hand-checked end to end -------------------------------------

def test_walkforward_hand_checked_split():
    df, split, signals, configs = two_way_setup()
    [r] = walk_forward(df, signals, configs, [split], min_trades=1)
    assert r.config_id == "win"
    # The pool holds ONLY the test-window trade, never the train trade.
    [t] = pooled_oos_trades([r])
    assert split.test_start <= t.signal_ts < split.test_end
    assert t.signal_ts == df.index[12]
    # Hand-derived (identical arithmetic to test_long_tp_exact_pnl):
    # entry = 100 * 1.0005 = 100.05; TP limit 106 on bar 15 (high 107);
    # net = (106 - 100.05) - 0.001*(100.05 + 106) = 5.74395
    assert t.entry_ts == df.index[13] and t.exit_ts == df.index[15]
    assert t.exit_reason == "tp"
    assert t.entry_price == pytest.approx(100.05, rel=1e-12)
    assert t.net_return == pytest.approx(5.74395 / 100.05, rel=1e-12)
    assert r.test["n"] == 1
    assert r.test["expectancy"] == pytest.approx(5.74395 / 100.05, rel=1e-12)
    # Train summary reflects the train-window trade of the SAME config.
    assert r.train["n"] == 1 and r.train["expectancy"] > 0


# -- aggregation -------------------------------------------------------------

def _trade(ts, net_return, r_multiple):
    return Trade(signal_ts=ts, entry_ts=ts, exit_ts=ts, direction="long",
                 confidence=5, entry_price=100.0,
                 exit_price=100.0 * (1 + net_return), stop_price=97.5,
                 tp_price=106.0, exit_reason="tp", stop_source="fixed_pct",
                 ambiguous_bar=False, bars_held=1, gross_return=net_return,
                 net_return=net_return, r_multiple=r_multiple)


def test_pooled_aggregation_is_plain_arithmetic():
    ts = pd.date_range("2025-01-01", periods=3, freq="1h", tz="UTC")
    r1 = _stub_result([_trade(ts[0], 0.02, 0.8), _trade(ts[1], -0.01, -1.0)])
    r2 = _stub_result([_trade(ts[2], 0.04, 1.6)])
    pooled = pooled_oos_trades([r1, r2])
    assert [t.signal_ts for t in pooled] == list(ts)
    s = summarize(pooled)
    assert s["n"] == 3
    assert s["expectancy"] == pytest.approx((0.02 - 0.01 + 0.04) / 3)
    assert s["win_rate"] == pytest.approx(2 / 3)
    assert s["profit_factor"] == pytest.approx((0.02 + 0.04) / 0.01)
    assert s["expectancy_r"] == pytest.approx((0.8 - 1.0 + 1.6) / 3)


def _stub_result(trades):
    from backtest.walkforward import SplitResult
    sp = Split(pd.Timestamp("2024-01-01", tz="UTC"),
               pd.Timestamp("2025-01-01", tz="UTC"),
               pd.Timestamp("2025-04-01", tz="UTC"))
    return SplitResult(sp, "x", {}, {}, trades)


# -- per-config signal sets + direction flip ---------------------------------

def test_flip_signals_inverts_direction_only():
    from backtest.walkforward import flip_signals
    df = make_df(TAPE)
    sigs = [make_signal(df.index[2], "long"), make_signal(df.index[4], "short")]
    flipped = flip_signals(sigs)
    assert [s.direction for s in flipped] == ["short", "long"]
    for a, b in zip(sigs, flipped):
        assert b.timestamp == a.timestamp
        assert b.envelope_upper == a.envelope_upper
        assert b.envelope_lower == a.envelope_lower
        assert b.confidence_0_10 == a.confidence_0_10
    assert [s.direction for s in sigs] == ["long", "short"]   # originals kept


def test_signal_sets_are_respected_per_config():
    """A veto variant sharing the base config must be judged on ITS OWN
    signal list: with the winning train signal vetoed, the variant can't
    reach min_trades while the base still can — and the pick's test window
    must use the pick's own list."""
    df, split, signals, _ = two_way_setup()
    cfg = BacktestConfig(**CFG_KW)
    configs = [("base", cfg), ("vetoed", cfg)]
    sets = {"vetoed": []}                      # everything vetoed
    cid, _c, train = select_config(df, signals, configs, split,
                                   min_trades=1, signal_sets=sets)
    assert cid == "base" and train["n"] == 1
    [r] = walk_forward(df, signals, configs, [split], min_trades=1,
                       signal_sets=sets)
    assert r.config_id == "base" and r.test["n"] == 1
    # now the base itself is the vetoed one: no config reaches min_trades
    [r2] = walk_forward(df, signals, [("vetoed", cfg)], [split],
                        min_trades=1, signal_sets=sets)
    assert r2.config_id is None and r2.trades == []


# -- matrix ------------------------------------------------------------------

def test_matrix_contains_the_candidate_family_and_costs_flow_through():
    configs = build_matrix(fee_rate=0.00055, slippage_rate=0.0002)
    assert len(configs) == 80
    ids = dict(configs)
    assert len(ids) == 80                       # ids are unique
    cand = ids["fix2.5+t6+rr2+c4"]
    assert cand.stop_method == "fixed_pct" and cand.fixed_pct == 0.025
    assert cand.min_confidence == 4 and cand.time_stop_bars == 6
    assert cand.min_rr == 2.0
    assert cand.fee_rate == 0.00055 and cand.slippage_rate == 0.0002
