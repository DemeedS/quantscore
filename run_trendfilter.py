"""TEST C — hard trend-alignment veto, walk-forward validated, two arms.

    .venv/bin/python run_trendfilter.py

Roman's #1 skip reason is the prevailing trend, so his real strategy may be
TREND-ALIGNED PULLBACKS — band-bounce entries that never fight the trend.
This is a third hypothesis, distinct from pure mean-reversion (loses OOS)
and pure breakout (works OOS). A soft counter-trend score penalty did not
predict; a hard categorical veto is a different mechanism and is tested on
its own terms.

PRE-REGISTERED 2026-07-31, before any run (user-confirmed in session,
AskUserQuestion; the definitions live in backtest/trendfilter.py and must
not be extended or re-tuned after seeing results):

- TREND DEFINITIONS (3, the declared maximum): maslope (50-day SMA slope
  vs one day earlier), bos (the SMC swing structure state each signal
  already carries), pricema (close vs 200-day SMA). Hard veto: longs only
  in UP trend, shorts only in DOWN; unknown/tie/neutral vetoes.
- ARM 1 (primary question): the veto on the EXISTING mean-reversion
  entries. Base engine config fixed as in Test B (plain 2.5% stop, band
  TP, no time/rr/conf filters) so the filter effect is readable. Walk-
  forward config space {base, maslope, bos, pricema} = 4, same splits and
  selection rule as the validated harness.
- ARM 2 (cheap bonus): the SAME vetoed signal sets on the TREND-FOLLOWING
  (flipped) entries. The full pre-registered 20-config matrix from
  run_trend.py, one walk-forward per signal set — a process-level paired
  comparison against the already-positive unfiltered baseline.
- SECONDARY, both arms: each variant FROZEN over the pooled OOS span —
  the paired read on identical time. Arm 1 frozen base = the Test B base
  config; Arm 2 frozen base = fix2.5+flip, declared here because it was
  the modal pick (30/89) of the already-published trend walk-forward — a
  closed experiment, not this test's results.
- BTC + ETH full Coinbase history, both cost tiers. Slices with n < 30
  are flagged unreliable. A negative result IS the finding.
"""

from __future__ import annotations

import dataclasses
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from backtest import BacktestConfig, buy_and_hold
from backtest.trendfilter import build_signal_sets
from backtest.walkforward import (COST_TIERS, STOP_VARIANTS, flip_signals,
                                  make_splits, walk_forward)
from data import DataConfig, DataGapError, load_bars
from quantscore import analyze
from run_macro import frozen_row
from run_trend import EXIT_VARIANTS, build_trend_matrix
from run_walkforward import WARMUP_BARS, aggregate

BANNER = """
================================= TEST C ======================================
Hard trend-alignment veto. Selection used train windows only; every reported
trade is out-of-sample. Signals not golden-master validated. Do not trade off
these numbers.
================================================================================"""

VARIANTS = ("base", "maslope", "bos", "pricema")

# Arm 2 frozen-comparison config: fix2.5+flip (see module docstring).
ARM2_FROZEN_KWARGS = dict(STOP_VARIANTS)["fix2.5"] | dict(EXIT_VARIANTS)["flip"]


def record(results, rows, trade_rows, **tags) -> None:
    for r in results:
        sp = r.split
        rows.append({**tags, "test_start": sp.test_start.date(),
                     "test_end": sp.test_end.date(), "picked": r.config_id,
                     "train_n": r.train["n"] if r.train else None,
                     "train_exp": r.train.get("expectancy") if r.train else None,
                     "test_n": r.test["n"] if r.test else None,
                     "test_exp": r.test.get("expectancy") if r.test else None})
        for t in r.trades:
            rec = dataclasses.asdict(t)
            rec.update(**tags, test_start=sp.test_start, picked=r.config_id)
            trade_rows.append(rec)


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

    split_rows, trade_rows, frozen_rows = [], [], {}
    for asset, df in frames.items():
        mr_signals = analyze(df).signals
        tf_signals = flip_signals(mr_signals)
        mr_sets = build_signal_sets(mr_signals, df["close"])
        tf_sets = build_signal_sets(tf_signals, df["close"])
        splits = make_splits(df.index[WARMUP_BARS], df.index[-1])
        oos_start = splits[0].test_start
        counts = {k: len(v) for k, v in mr_sets.items()}
        print(f"\n########## {asset}: {len(df)} bars, {len(mr_signals)} signals; "
              f"after veto {counts}; {len(splits)} splits ##########")

        for tier, costs in COST_TIERS.items():
            sizing_cfg = BacktestConfig(**costs)
            bh = buy_and_hold(df[df.index >= oos_start], sizing_cfg)

            # ---- ARM 1: veto on the mean-reversion entries -----------------
            base_cfg = BacktestConfig(stop_method="fixed_pct", fixed_pct=0.025,
                                      **costs)
            configs = [(cid, base_cfg) for cid in VARIANTS]
            results = walk_forward(df, mr_signals, configs, splits,
                                   signal_sets=mr_sets)
            print(f"\n=== ARM 1 {asset} / {tier} — per split ===")
            for r in results:
                sp = r.split
                if r.config_id is None:
                    print(f"{sp.test_start.date()}  SKIPPED")
                else:
                    exp = (f"{r.test['expectancy']:+.2%}" if r.test["n"]
                           else "   —  ")
                    print(f"{sp.test_start.date()} -> {sp.test_end.date()}  "
                          f"{r.config_id:<8} train n={r.train['n']:<4} "
                          f"exp {r.train['expectancy']:+.2%}   "
                          f"test n={r.test['n']:<3} exp {exp}")
            record(results, split_rows, trade_rows,
                   arm="arm1", asset=asset, tier=tier, variant="selected")
            aggregate(results, sizing_cfg, f"ARM 1 {asset} / {tier}")
            for cid in VARIANTS:
                sigs = mr_signals if cid == "base" else mr_sets[cid]
                frozen_rows[("arm1", asset, tier, cid)] = frozen_row(
                    df, sigs, oos_start, base_cfg)

            # ---- ARM 2: the same veto on the flipped entries ---------------
            arm2_cfg = BacktestConfig(**ARM2_FROZEN_KWARGS, **costs)
            for cid in VARIANTS:
                sigs = tf_signals if cid == "base" else tf_sets[cid]
                results = walk_forward(df, sigs, build_trend_matrix(**costs),
                                       splits)
                record(results, split_rows, trade_rows,
                       arm="arm2", asset=asset, tier=tier, variant=cid)
                aggregate(results, sizing_cfg, f"ARM 2 {asset} / {tier} / {cid}")
                frozen_rows[("arm2", asset, tier, cid)] = frozen_row(
                    df, sigs, oos_start, arm2_cfg)

            print(f"\nbuy & hold {asset} over the same OOS span: "
                  f"{bh.total_return:+.1%} (max drawdown {bh.max_drawdown:.1%})")

    print("\n=== SECONDARY: each variant FROZEN over the full OOS span "
          "(paired comparison, identical span) ===")
    table = pd.DataFrame(frozen_rows).T
    table.index.names = ["arm", "asset", "tier", "variant"]
    for col in ("win_rate", "expectancy", "total_ret", "max_dd"):
        table[col] = table[col].map(
            lambda x: f"{x:+.2%}" if pd.notna(x) else "—")
    table["pf"] = table["pf"].map(
        lambda x: f"{x:.3f}" if pd.notna(x) else "—")
    print(table.to_string())

    out = Path("data")
    pd.DataFrame(split_rows).to_csv(out / "trendfilter_splits.csv", index=False)
    pd.DataFrame(trade_rows).to_csv(out / "trendfilter_trades.csv", index=False)
    pd.DataFrame(frozen_rows).T.to_csv(out / "trendfilter_frozen.csv")
    print(f"\nwritten: {out}/trendfilter_splits.csv, "
          f"{out}/trendfilter_trades.csv, {out}/trendfilter_frozen.csv")
    print(BANNER)
    return 0


if __name__ == "__main__":
    sys.exit(main())
