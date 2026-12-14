"""Roman's R:R entry filter vs hand-computed truths.

R:R is evaluated AT THE FILL (agreed 2026-07-11): reward = |opposite band -
slipped entry|, risk = |slipped entry - derived stop|. Zero-cost configs make
the geometry exact; every expected number is derived in comments, never from
running the engine.
"""

import pytest

from backtest import BacktestConfig, simulate
from tests.test_backtest_engine import BASE, make_df, make_signal

# Zero costs: entry fills at the bar-3 open = 100 exactly.
FREE_2PCT = dict(stop_method="fixed_pct", fixed_pct=0.02,
                 fee_rate=0.0, slippage_rate=0.0)


# ------------------------------------------------------------ rr geometry ----

def test_rr_recorded_long():
    df = make_df(BASE)
    cfg = BacktestConfig(**FREE_2PCT)                    # filter OFF
    # entry = 100, stop = 98 (2%), TP = 106 -> rr = 6 / 2 = 3.0
    [t] = simulate(df, [make_signal(df.index[2], "long")], cfg).trades
    assert t.rr == pytest.approx(3.0, rel=1e-12)


def test_rr_recorded_short():
    # Falling tape so the short survives to end of data; rr set at entry.
    bars = [
        (100, 101, 99, 100),
        (100, 101, 99, 100),
        (100, 101.5, 99, 101),   # signal bar
        (100, 100.5, 98, 99),    # entry at open = 100
        (99, 99.5, 97, 98),
        (98, 98.5, 96.5, 97),
    ]
    df = make_df(bars)
    cfg = BacktestConfig(**FREE_2PCT)
    # entry = 100, stop = 102 (2% up), TP = lower band 94 -> rr = 6 / 2 = 3.0
    [t] = simulate(df, [make_signal(df.index[2], "short")], cfg).trades
    assert t.rr == pytest.approx(3.0, rel=1e-12)


def test_rr_uses_slipped_fill_and_derived_stop():
    df = make_df(BASE)
    cfg = BacktestConfig(stop_method="fixed_pct", fixed_pct=0.02)  # costs ON
    # fill = 100 * 1.0005 = 100.05; stop = 100.05 * 0.98; TP = 106
    # rr = (106 - 100.05) / (100.05 * 0.02) = 5.95 / 2.001
    [t] = simulate(df, [make_signal(df.index[2], "long")], cfg).trades
    assert t.rr == pytest.approx(5.95 / 2.001, rel=1e-12)


# ------------------------------------------------------------ entry filter ----

def test_filter_skips_low_rr_setup():
    df = make_df(BASE)
    cfg = BacktestConfig(min_rr=2.0, **FREE_2PCT)
    # TP at 102 -> rr = 2 / 2 = 1.0 < 2.0 -> skipped, no trade
    res = simulate(df, [make_signal(df.index[2], "long", tp_upper=102.0)], cfg)
    assert res.trades == []
    [skip] = res.skipped
    assert skip.reason == "below_min_rr"


def test_filter_keeps_high_rr_setup():
    df = make_df(BASE)
    cfg = BacktestConfig(min_rr=2.0, **FREE_2PCT)
    # TP at 106 -> rr = 6 / 2 = 3.0 >= 2.0 -> traded
    res = simulate(df, [make_signal(df.index[2], "long", tp_upper=106.0)], cfg)
    assert len(res.trades) == 1
    assert res.skipped == []
    assert res.trades[0].rr == pytest.approx(3.0, rel=1e-12)


def test_filter_boundary_exactly_at_threshold_passes():
    df = make_df(BASE)
    cfg = BacktestConfig(min_rr=2.0, **FREE_2PCT)
    # TP at 104 -> rr = 4 / 2 = 2.0 == threshold -> kept (skip is strictly <)
    res = simulate(df, [make_signal(df.index[2], "long", tp_upper=104.0)], cfg)
    assert len(res.trades) == 1


def test_filter_off_by_default():
    df = make_df(BASE)
    cfg = BacktestConfig(**FREE_2PCT)
    # the 1:1 setup that min_rr=2 rejects trades fine with the filter off
    res = simulate(df, [make_signal(df.index[2], "long", tp_upper=102.0)], cfg)
    assert len(res.trades) == 1


def test_invalid_setup_never_closes_position_under_replace():
    # Position opens on the first signal and hovers (no TP/stop touch); a
    # second, R:R-failing signal must NOT close it even under 'replace'.
    bars = [
        (100, 101, 99, 100),
        (100, 101, 99, 100),
        (100, 100.5, 98, 98.5),  # signal 1 bar
        (100, 101, 99, 100),     # entry at open = 100
        (100, 101, 99, 98.6),    # signal 2 bar (close back below band)
        (100, 101, 99, 100),
        (100, 101, 99, 100),
    ]
    df = make_df(bars)
    cfg = BacktestConfig(min_rr=2.0, on_signal_while_open="replace",
                         **FREE_2PCT)
    sigs = [make_signal(df.index[2], "long", tp_upper=106.0),   # rr 3, taken
            make_signal(df.index[4], "long", tp_upper=102.0)]   # rr 1, skipped
    res = simulate(df, sigs, cfg)
    [t] = res.trades
    assert t.exit_reason == "end_of_data"        # never replaced
    [skip] = res.skipped
    assert skip.reason == "below_min_rr"         # not 'in_position' either


def test_min_rr_config_validation():
    with pytest.raises(ValueError, match="min_rr"):
        BacktestConfig(min_rr=0.0)
    with pytest.raises(ValueError, match="min_rr"):
        BacktestConfig(min_rr=-2.0)
