"""Backtester no-lookahead: trades computed on data truncated at bar t are
identical to the full run's trades, except (allowed) a trade still open at
the truncation edge, which the truncated run force-closes as end_of_data.

Runs offline on the same shocked synthetic tape as the pipeline test, so
signals (and therefore trades) genuinely exist on both sides of the cutoffs.
"""

import pytest

from data import clean
from backtest import BacktestConfig, simulate
from quantscore import analyze
from tests.test_pipeline_no_lookahead import SyntheticSource

CFG = BacktestConfig(stop_method="fixed_pct", fixed_pct=0.025)
CFG_EXITS = BacktestConfig(stop_method="fixed_pct", fixed_pct=0.025,
                           time_stop_bars=12, breakeven=True)
# 0.52 sits INSIDE the synthetic tape's rr range (~0.51-0.57 with the 2.5%
# stop), so the filter genuinely skips some signals and keeps others here.
CFG_RR = BacktestConfig(stop_method="fixed_pct", fixed_pct=0.025,
                        time_stop_bars=6, min_rr=0.52)


@pytest.mark.parametrize("cfg", [CFG, CFG_EXITS, CFG_RR],
                         ids=["base", "time12+be", "t6+rr0.52"])
def test_truncated_backtest_matches_full_run(cfg):
    df_full = clean(SyntheticSource().frame)
    res_full = simulate(df_full, analyze(df_full).signals, cfg)
    assert len(res_full.trades) >= 2, "tape produced too few trades to compare"

    for cutoff in (1350, 1450):
        df_part = df_full.iloc[:cutoff]
        res_part = simulate(df_part, analyze(df_part).signals, cfg)
        assert res_part.trades, f"no trades before bar {cutoff}"

        for i, t_part in enumerate(res_part.trades):
            t_full = res_full.trades[i]
            if (i == len(res_part.trades) - 1
                    and t_part.exit_reason == "end_of_data"):
                # the only allowed difference: still-open trade at the edge —
                # its signal and entry must still match the full run exactly
                assert t_part.signal_ts == t_full.signal_ts
                assert t_part.entry_ts == t_full.entry_ts
                assert t_part.entry_price == t_full.entry_price
                assert t_part.stop_price == t_full.stop_price
            else:
                assert t_part == t_full   # field-for-field, bitwise floats
