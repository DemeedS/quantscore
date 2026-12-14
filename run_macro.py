"""TEST B — independent macro regime filter on the EXISTING mean-reversion
signals, walk-forward validated.

    .venv/bin/python run_macro.py

PRE-REGISTERED 2026-07-30, before any run (user-confirmed in session; the
regime definitions and windows below were declared ONCE and must not be
searched or adjusted after seeing results):

- MACRO DATA: Yahoo daily closes, SPY and DX-Y.NYB (the dollar index —
  user-chosen over UUP). Alignment contract in data/macro.py: the close for
  session date D is usable from D+1 00:00 UTC, forward-filled — never early.
- REGIMES (2, declared): risk-on(SPY) = close > its 200-day SMA;
  risk-on($) = DXY close < its 20-day SMA (dollar falling).
- FILTERS (3 variants, the declared maximum), applied as a VETO on signals
  before the engine:
      spy      trade only when SPY is risk-on (both directions)
      dxy      trade only when the dollar is risk-on
      spydir   longs only when SPY risk-on, shorts only when SPY risk-off
- BASE (fixed, user-chosen): plain 2.5% stop, band TP, no time/rr/conf
  filters — the bare mean-reversion strategy, so the filter effect is
  statistically readable (~120+ OOS trades), not strangled to n<10.
- PRIMARY: walk-forward, config space {base, spy, dxy, spydir} = 4, same
  splits and selection rule as the validated harness. SECONDARY reference:
  each variant frozen over the pooled OOS span — the paired
  filtered-vs-unfiltered read on identical signals.

The question this answers: does genuinely INDEPENDENT information (not
derived from BTC price) improve the expectancy of Roman's signals, or not?
A negative answer is a finding, not a bug.
"""

from __future__ import annotations

import dataclasses
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from backtest import (BacktestConfig, buy_and_hold, portfolio_equity,
                      simulate, summarize)
from backtest.walkforward import (COST_TIERS, make_splits, signals_between,
                                  walk_forward)
from data import DataConfig, DataGapError, load_bars
from data.macro import daily_to_hourly, fetch_daily_closes, sma_regime
from quantscore import analyze
from run_walkforward import WARMUP_BARS, aggregate

BANNER = """
================================= TEST B ======================================
Macro regime veto on the existing mean-reversion signals. Selection used
train windows only; every reported trade is out-of-sample. Signals not
golden-master validated. Do not trade off these numbers.
================================================================================"""

SPY_SMA_DAYS = 200
DXY_SMA_DAYS = 20


def build_signal_sets(signals: list, spy_on: pd.Series,
                      dxy_on: pd.Series) -> dict[str, list]:
    sets = {
        "spy": [s for s in signals if bool(spy_on.loc[s.timestamp])],
        "dxy": [s for s in signals if bool(dxy_on.loc[s.timestamp])],
        "spydir": [s for s in signals
                   if bool(spy_on.loc[s.timestamp]) == (s.direction == "long")],
    }
    return sets


def frozen_row(df: pd.DataFrame, sigs: list, start, cfg: BacktestConfig) -> dict:
    res = simulate(df, signals_between(sigs, start, df.index[-1]
                                       + pd.Timedelta(hours=1)), cfg)
    s = summarize(res.trades)
    port = portfolio_equity(res.trades, cfg, start_ts=start)
    return {"n": s["n"], "flag": "" if s["n"] >= 30 else "n<30!",
            "win_rate": s.get("win_rate"), "expectancy": s.get("expectancy"),
            "pf": s.get("profit_factor"), "total_ret": port.total_return,
            "max_dd": port.max_drawdown}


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

    t0 = datetime(2015, 1, 1, tzinfo=timezone.utc)
    t1 = datetime.now(timezone.utc)
    spy = fetch_daily_closes("SPY", t0, t1)
    dxy = fetch_daily_closes("DX-Y.NYB", t0, t1)
    spy_on_d = sma_regime(spy, SPY_SMA_DAYS, above=True)
    dxy_on_d = sma_regime(dxy, DXY_SMA_DAYS, above=False)
    print(f"\nmacro    SPY {spy.index[0].date()} -> {spy.index[-1].date()} "
          f"({len(spy)} dailies, risk-on {spy_on_d.mean():.0%});  "
          f"DXY {dxy.index[0].date()} -> {dxy.index[-1].date()} "
          f"({len(dxy)} dailies, risk-on {dxy_on_d.mean():.0%})")

    split_rows, trade_rows, frozen_rows = [], [], {}
    for asset, df in frames.items():
        signals = analyze(df).signals
        spy_on = daily_to_hourly(spy_on_d.astype(float), df.index) > 0.5
        dxy_on = daily_to_hourly(dxy_on_d.astype(float), df.index) > 0.5
        sets = build_signal_sets(signals, spy_on, dxy_on)
        splits = make_splits(df.index[WARMUP_BARS], df.index[-1])
        counts = {k: len(v) for k, v in sets.items()}
        print(f"\n########## {asset}: {len(signals)} signals; after veto "
              f"{counts} ; {len(splits)} splits ##########")

        for tier, costs in COST_TIERS.items():
            cfg = BacktestConfig(stop_method="fixed_pct", fixed_pct=0.025,
                                 **costs)
            configs = [(cid, cfg) for cid in ("base", "spy", "dxy", "spydir")]
            results = walk_forward(df, signals, configs, splits,
                                   signal_sets=sets)
            print(f"\n=== {asset} / {tier} — per split ===")
            for r in results:
                sp = r.split
                if r.config_id is None:
                    print(f"{sp.test_start.date()}  SKIPPED")
                else:
                    exp = (f"{r.test['expectancy']:+.2%}" if r.test["n"]
                           else "   —  ")
                    print(f"{sp.test_start.date()} -> {sp.test_end.date()}  "
                          f"{r.config_id:<7} train n={r.train['n']:<4} "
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
            aggregate(results, cfg, f"{asset} / {tier}: all OOS windows")
            oos_start = splits[0].test_start
            bh = buy_and_hold(df[df.index >= oos_start], cfg)
            print(f"buy & hold over the same OOS span: {bh.total_return:+.1%} "
                  f"(max drawdown {bh.max_drawdown:.1%})")

            for cid in ("base", "spy", "dxy", "spydir"):
                sigs = sets.get(cid, signals) if cid != "base" else signals
                frozen_rows[(asset, tier, cid)] = frozen_row(df, sigs,
                                                             oos_start, cfg)

    print("\n=== SECONDARY: each variant FROZEN over the full OOS span "
          "(paired comparison, same signals) ===")
    table = pd.DataFrame(frozen_rows).T
    table.index.names = ["asset", "tier", "variant"]
    for col in ("win_rate", "expectancy", "total_ret", "max_dd"):
        table[col] = table[col].map(
            lambda x: f"{x:+.2%}" if pd.notna(x) else "—")
    table["pf"] = table["pf"].map(
        lambda x: f"{x:.3f}" if pd.notna(x) else "—")
    print(table.to_string())

    out = Path("data")
    pd.DataFrame(split_rows).to_csv(out / "macro_walkforward_splits.csv",
                                    index=False)
    pd.DataFrame(trade_rows).to_csv(out / "macro_walkforward_trades.csv",
                                    index=False)
    pd.DataFrame(frozen_rows).T.to_csv(out / "macro_frozen_summary.csv")
    print(f"\nwritten: {out}/macro_walkforward_splits.csv, "
          f"{out}/macro_walkforward_trades.csv, {out}/macro_frozen_summary.csv")
    print(BANNER)
    return 0


if __name__ == "__main__":
    sys.exit(main())
