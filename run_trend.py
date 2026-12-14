"""TEST A — trend-following hypothesis, walk-forward only.

    .venv/bin/python run_trend.py

PRE-REGISTERED 2026-07-30, before any run (user-confirmed in session; do not
extend after seeing results — every extra combination is selection bias):

- ENTRIES: the existing envelope-cross events with direction FLIPPED
  (walkforward.flip_signals): close crossing ABOVE the upper band = LONG
  breakout, BELOW the lower band = SHORT. The confidence score is NOT used
  (its factors are mean-reversion-designed); no min_rr (band geometry is
  meaningless here); no time stop; no break-even.
- GRID, 20 configs: the 5 existing stops (fix1.5 / fix2.0 / fix2.5 /
  atr 2.0x / struct) x 4 exits:
      trail  trailing stop, k = 2.0 (the existing atr_multiple value,
             not tuned), no profit target
      tp2R   limit target at 2R, initial stop holds
      tp3R   limit target at 3R, initial stop holds
      flip   stop-and-reverse on the opposite signal, no target
- WALK-FORWARD: identical to the validated harness — 12mo train -> 3mo test,
  step 3mo; selection = max train expectancy among configs with >= 10 train
  trades, else the split is skipped. BTC + ETH full Coinbase history, both
  cost tiers. There is no candidate config and therefore NO frozen test:
  the walk-forward aggregate IS the result.

NOTE this is not a clean mirror of the mean-reversion test (stop/TP geometry
is asymmetric) — it is measured on its own terms, not inferred.
"""

from __future__ import annotations

import dataclasses
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from backtest import BacktestConfig, buy_and_hold
from backtest.walkforward import (COST_TIERS, STOP_VARIANTS, flip_signals,
                                  make_splits, walk_forward)
from data import DataConfig, DataGapError, load_bars
from quantscore import analyze
from run_walkforward import WARMUP_BARS, aggregate

BANNER = """
================================= TEST A ======================================
Trend-following (flipped entries). Selection used train windows only; every
reported trade is out-of-sample. Signals not golden-master validated. Do not
trade off these numbers.
================================================================================"""

EXIT_VARIANTS = (
    ("trail", {"tp_mode": "none", "trail_atr_mult": 2.0}),
    ("tp2R", {"tp_mode": "r_multiple", "tp_r": 2.0}),
    ("tp3R", {"tp_mode": "r_multiple", "tp_r": 3.0}),
    ("flip", {"tp_mode": "none",
              "on_signal_while_open": "replace_opposite"}),
)


def build_trend_matrix(**cost_kwargs) -> list[tuple[str, BacktestConfig]]:
    configs = []
    for slabel, stop_kw in STOP_VARIANTS:
        for elabel, exit_kw in EXIT_VARIANTS:
            configs.append((f"{slabel}+{elabel}", BacktestConfig(
                **stop_kw, **exit_kw, **cost_kwargs)))
    return configs


def main(argv=None) -> int:
    logging.basicConfig(level=logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    print(BANNER)
    coinbase = dict(source="ccxt", exchange="coinbase")
    try:
        frames = {
            "BTC": load_bars(DataConfig(symbol="BTC/USD",
                                        start=datetime(2016, 3, 1), **coinbase)),
            "ETH": load_bars(DataConfig(symbol="ETH/USD",
                                        start=datetime(2016, 8, 1), **coinbase)),
        }
    except DataGapError as e:
        print(f"\nABORTED — {e}", file=sys.stderr)
        return 1

    split_rows, trade_rows = [], []
    for asset, df in frames.items():
        signals = flip_signals(analyze(df).signals)
        splits = make_splits(df.index[WARMUP_BARS], df.index[-1])
        print(f"\n########## {asset}: {len(df)} bars, {len(signals)} flipped "
              f"signals, {len(splits)} splits ##########")
        for tier, costs in COST_TIERS.items():
            configs = build_trend_matrix(**costs)
            results = walk_forward(df, signals, configs, splits)
            print(f"\n=== {asset} / {tier} — per split ===")
            for r in results:
                sp = r.split
                if r.config_id is None:
                    print(f"{sp.test_start.date()}  SKIPPED")
                else:
                    exp = (f"{r.test['expectancy']:+.2%}" if r.test["n"]
                           else "   —  ")
                    print(f"{sp.test_start.date()} -> {sp.test_end.date()}  "
                          f"{r.config_id:<14} train n={r.train['n']:<4} "
                          f"exp {r.train['expectancy']:+.2%}   "
                          f"test n={r.test['n']:<3} exp {exp}")
                split_rows.append({
                    "asset": asset, "tier": tier,
                    "test_start": sp.test_start.date(),
                    "test_end": sp.test_end.date(), "picked": r.config_id,
                    "train_n": r.train["n"] if r.train else None,
                    "train_exp": r.train.get("expectancy") if r.train else None,
                    "test_n": r.test["n"] if r.test else None,
                    "test_exp": r.test.get("expectancy") if r.test else None})
                for t in r.trades:
                    rec = dataclasses.asdict(t)
                    rec.update(asset=asset, tier=tier,
                               test_start=sp.test_start, picked=r.config_id)
                    trade_rows.append(rec)
            cfg = BacktestConfig(**costs)
            aggregate(results, cfg, f"{asset} / {tier}: all OOS windows")
            oos_window = df[df.index >= splits[0].test_start]
            bh = buy_and_hold(oos_window, cfg)
            print(f"buy & hold over the same OOS span: {bh.total_return:+.1%} "
                  f"(max drawdown {bh.max_drawdown:.1%})")

    out = Path("data")
    pd.DataFrame(split_rows).to_csv(out / "trend_walkforward_splits.csv",
                                    index=False)
    pd.DataFrame(trade_rows).to_csv(out / "trend_walkforward_trades.csv",
                                    index=False)
    print(f"\nwritten: {out}/trend_walkforward_splits.csv, "
          f"{out}/trend_walkforward_trades.csv")
    print(BANNER)
    return 0


if __name__ == "__main__":
    sys.exit(main())
