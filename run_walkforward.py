"""Walk-forward validation over all Coinbase BTC history.

    .venv/bin/python run_walkforward.py

For every rolling split (12mo train -> 3mo test, step 3mo), the best of the
80-config matrix is selected ON TRAIN DATA ONLY (pre-registered rule: max
per-trade expectancy, >= 10 train trades, else the split is skipped), then
applied FROZEN to the test window it never saw. All out-of-sample trades are
pooled per cost tier. This measures the selection PROCESS that produced the
in-sample candidate — not any single config. See backtest/walkforward.py for
the pre-registered decisions; nothing here may be tuned to an outcome.
"""

from __future__ import annotations

import dataclasses
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from backtest import BacktestConfig, portfolio_equity, summarize
from backtest.walkforward import (COST_TIERS, build_matrix, make_splits,
                                  pooled_oos_trades, walk_forward)
from data import DataConfig, DataGapError, load_bars
from quantscore import analyze

WARMUP_BARS = 1100
# First bar the in-sample tuning run ever touched (Alpaca cache head).
# Splits whose test window ends before this are strictly pre-tuning.
TUNING_TOUCH = pd.Timestamp("2024-05-20", tz="UTC")

BANNER = """
================================ WALK-FORWARD ==================================
Selection used train windows only (pre-registered rule); every reported trade
is from a test window the selection never saw. Signals remain not golden-
master validated. Do not trade off these numbers.
================================================================================"""


def aggregate(results, cfg: BacktestConfig, label: str) -> None:
    picked = [r for r in results if r.config_id is not None]
    traded = [r for r in picked if r.test["n"] > 0]
    trades = pooled_oos_trades(results)
    print(f"\n--- {label}: {len(results)} splits, {len(picked)} with a pick, "
          f"{len(results) - len(picked)} skipped (<10 train trades), "
          f"{len(picked) - len(traded)} picks took 0 test trades ---")
    if not trades:
        print("no out-of-sample trades")
        return
    s = summarize(trades)
    port = portfolio_equity(trades, cfg, start_ts=results[0].split.test_start)
    positive = sum(r.test["expectancy"] > 0 for r in traded)
    print(f"OOS trades {s['n']:4d}   expectancy {s['expectancy']:+.2%}"
          f"   exp_R {s['expectancy_r']:+.3f}   win rate {s['win_rate']:.1%}"
          f"   PF {s['profit_factor']:.3f}")
    print(f"portfolio  total return {port.total_return:+.1%}   "
          f"max drawdown {port.max_drawdown:.1%}")
    print(f"train-selected config stayed positive OOS in "
          f"{positive}/{len(traded)} windows that traded "
          f"({positive / len(traded):.0%})")


def main(argv=None) -> int:
    logging.basicConfig(level=logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    try:
        df = load_bars(DataConfig(source="ccxt", exchange="coinbase",
                                  symbol="BTC/USD", start=datetime(2016, 3, 1)))
    except DataGapError as e:
        print(f"\nABORTED — {e}", file=sys.stderr)
        return 1

    signals = analyze(df).signals
    anchor = df.index[WARMUP_BARS]          # first envelope-primed bar
    splits = make_splits(anchor, df.index[-1])

    print(BANNER)
    print(f"\ndata     {len(df)} bars {df.index[0]} -> {df.index[-1]}"
          f"  ({len(signals)} signals)")
    print(f"splits   {len(splits)} x (12mo train -> 3mo test, step 3mo), "
          f"anchored {anchor}")

    split_rows = []
    trade_rows = []
    for tier, costs in COST_TIERS.items():
        configs = build_matrix(**costs)
        results = walk_forward(df, signals, configs, splits)

        print(f"\n=== TIER {tier} (fee {costs['fee_rate']:.3%}, "
              f"slip {costs['slippage_rate']:.3%}) — per split ===")
        for r in results:
            sp = r.split
            row = {"tier": tier,
                   "test_start": sp.test_start.date(),
                   "test_end": sp.test_end.date(),
                   "pre_tuning": sp.test_end <= TUNING_TOUCH,
                   "picked": r.config_id,
                   "train_n": r.train["n"] if r.train else None,
                   "train_exp": r.train.get("expectancy") if r.train else None,
                   "test_n": r.test["n"] if r.test else None,
                   "test_exp": r.test.get("expectancy") if r.test else None}
            split_rows.append(row)
            if r.config_id is None:
                print(f"{sp.test_start.date()} -> {sp.test_end.date()}  SKIPPED "
                      f"(no config reached 10 train trades)")
            else:
                exp = (f"{r.test['expectancy']:+.2%}" if r.test["n"]
                       else "   —  ")
                print(f"{sp.test_start.date()} -> {sp.test_end.date()}  "
                      f"{r.config_id:<22} train n={r.train['n']:<4} "
                      f"exp {r.train['expectancy']:+.2%}   "
                      f"test n={r.test['n']:<3} exp {exp}")
            for t in r.trades:
                rec = dataclasses.asdict(t)
                rec["tier"] = tier
                rec["test_start"] = sp.test_start
                rec["picked"] = r.config_id
                trade_rows.append(rec)

        sizing_cfg = BacktestConfig(**costs)
        aggregate(results, sizing_cfg, f"{tier}: ALL windows")
        pre = [r for r in results if r.split.test_end <= TUNING_TOUCH]
        aggregate(results=pre, cfg=sizing_cfg,
                  label=f"{tier}: strictly PRE-TUNING windows "
                        f"(test ends before {TUNING_TOUCH.date()})")

    out = Path("data")
    pd.DataFrame(split_rows).to_csv(out / "walkforward_splits.csv", index=False)
    pd.DataFrame(trade_rows).to_csv(out / "walkforward_trades.csv", index=False)
    print(f"\nwritten: {out}/walkforward_splits.csv, {out}/walkforward_trades.csv")
    print(BANNER)
    return 0


if __name__ == "__main__":
    sys.exit(main())
