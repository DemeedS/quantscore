"""Exit/entry-model experiment: {stop} x {time stop} x {R:R filter}.

    .venv/bin/python run_exits.py                 # full 32-config matrix
    .venv/bin/python run_exits.py --rr-grid 2     # single R:R threshold
    .venv/bin/python run_exits.py --be            # re-include break-even axis

Two measured hypotheses from Roman:
- TIME STOP (2026-07-07): losers enter, chop sideways, stop out before the
  move — cut them after N bars. Measured: helps, shorter better (t6).
- R:R FILTER (2026-07-11): he SKIPS any setup with reward:risk <= 1:1 and
  only trades >= 1:2 (reward = entry to opposite band, risk = entry to stop).
  Hypothesis: this is why his honest edge works — it skips mid-corridor chop.

This script MEASURES; it does not pick winners, and engine defaults keep
every feature OFF. Break-even measured ~neutral 2026-07-07, so its axis is
excluded unless --be.

Writes data/backtest_exits_summary.csv and data/backtest_exits_trades.csv.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from backtest import (BacktestConfig, buy_and_hold, confidence_buckets,
                      portfolio_equity, simulate, summarize)
from data import DataConfig, DataGapError, load_bars
from quantscore import analyze

BANNER = """
================================ PRELIMINARY ===================================
Signals are code-verified against Roman's current Pine source but NOT yet
bar-exact golden-master validated (Repainting-OFF export pending). The exit-
METHOD ranking is robust to minor signal differences; the absolute numbers are
not. Single in-sample backtest — optimistic by construction. Real validation
needs out-of-sample + forward testing. Do not trade off these numbers.
================================================================================"""

# Stop axis per Roman (2026-07-11): his stop is 1.5%-2% varying with setup.
STOP_VARIANTS = (
    ("fix1.5", {"stop_method": "fixed_pct", "fixed_pct": 0.015}),
    ("fix2.0", {"stop_method": "fixed_pct", "fixed_pct": 0.02}),
    ("atr",    {"stop_method": "atr"}),
    ("struct", {"stop_method": "structure"}),
)
DEFAULT_N_GRID = (6,)            # t6 won the 2026-07-07 time-stop sweep
DEFAULT_RR_GRID = (1.5, 2.0, 3.0)
PCT = ["win_rate", "expectancy"]


def build_configs(stop_variants=STOP_VARIANTS, n_grid=DEFAULT_N_GRID,
                  rr_grid=DEFAULT_RR_GRID, be_flags=(False,),
                  be_trigger: float = 1.0,
                  **cfg_kwargs) -> list[tuple[str, BacktestConfig]]:
    """The full matrix, plain baselines first within each stop variant.
    Config ids read like 'fix1.5+t6+rr2': stop, +tN time stop, +rrX filter."""
    configs = []
    for label, stop_kw in stop_variants:
        for n in (None, *n_grid):
            for rr in (None, *rr_grid):
                for be in be_flags:
                    cid = (label + (f"+t{n}" if n else "")
                           + (f"+rr{rr:g}" if rr else "")
                           + ("+be" if be else ""))
                    configs.append((cid, BacktestConfig(
                        time_stop_bars=n, min_rr=rr, breakeven=be,
                        breakeven_trigger_r=be_trigger,
                        **stop_kw, **cfg_kwargs)))
    return configs


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--source", default="alpaca", choices=["alpaca", "ccxt"])
    p.add_argument("--symbol", default="BTC/USD")
    p.add_argument("--exchange", default=None)
    p.add_argument("--timeframe", default="1h")
    p.add_argument("--start", type=datetime.fromisoformat, default=None)
    p.add_argument("--end", type=datetime.fromisoformat, default=None)
    p.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    p.add_argument("--fee", type=float, default=0.001)
    p.add_argument("--slip", type=float, default=0.0005)
    p.add_argument("--min-conf", type=int, default=0)
    p.add_argument("--policy", default="ignore", choices=["ignore", "replace"])
    p.add_argument("--n-grid", default="6",
                   help="comma-separated time-stop bar counts")
    p.add_argument("--rr-grid", default="1.5,2,3",
                   help="comma-separated min R:R thresholds")
    p.add_argument("--be", action="store_true",
                   help="re-include the break-even on/off axis")
    p.add_argument("--be-trigger", type=float, default=1.0,
                   help="break-even trigger in R units")
    p.add_argument("--top", type=int, default=3,
                   help="print confidence buckets for the top K configs")
    p.add_argument("--out-dir", type=Path, default=Path("data"))
    return p.parse_args(argv)


def fmt(df: pd.DataFrame) -> str:
    df = df.copy()
    for col in df.columns:
        if col in PCT:
            df[col] = df[col].map(lambda x: f"{x:+.2%}" if pd.notna(x) else "—")
        elif df[col].dtype == float:
            df[col] = df[col].map(lambda x: f"{x:+.3f}" if pd.notna(x) else "—")
    return df.to_string()


def main(argv=None) -> int:
    logging.basicConfig(level=logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    a = parse_args(argv)
    n_grid = tuple(int(x) for x in a.n_grid.split(",") if x)
    rr_grid = tuple(float(x) for x in a.rr_grid.split(",") if x)

    data_cfg = DataConfig(source=a.source, symbol=a.symbol, exchange=a.exchange,
                          timeframe=a.timeframe, start=a.start, end=a.end,
                          cache_dir=a.cache_dir)
    _, analysis_start, _ = data_cfg.resolve_window()
    try:
        df = load_bars(data_cfg)
    except DataGapError as e:
        print(f"\nABORTED — {e}", file=sys.stderr)
        return 1

    # Signals are computed ONCE; every config replays the same list.
    signals = [s for s in analyze(df).signals
               if s.timestamp >= pd.Timestamp(analysis_start)]
    window = df.loc[pd.Timestamp(analysis_start):]

    print(BANNER)
    print(f"\nwindow      {window.index[0]} -> {window.index[-1]}"
          f"  ({len(window)} bars, {len(signals)} signals)")
    print(f"costs       fee {a.fee:.3%}/side, slippage {a.slip:.3%} on market fills")
    print(f"time grid   {list(n_grid)}   rr grid  {list(rr_grid)}   "
          f"be axis {'on (+' + format(a.be_trigger, 'g') + 'R)' if a.be else 'off'}   "
          f"policy {a.policy}   min-conf {a.min_conf}")

    configs = build_configs(n_grid=n_grid, rr_grid=rr_grid,
                            be_flags=(False, True) if a.be else (False,),
                            be_trigger=a.be_trigger, fee_rate=a.fee,
                            slippage_rate=a.slip,
                            on_signal_while_open=a.policy,
                            min_confidence=a.min_conf)
    rows = {}
    buckets = {}
    all_trades = []
    for cid, cfg in configs:
        res = simulate(df, signals, cfg)
        s = summarize(res.trades)
        port = portfolio_equity(res.trades, cfg, start_ts=window.index[0])
        buckets[cid] = confidence_buckets(res.trades)
        rows[cid] = {
            "trades": s["n"],
            "win_rate": s.get("win_rate"),
            "expectancy": s.get("expectancy"),
            "exp_R": s.get("expectancy_r"),
            "pf": s.get("profit_factor"),
            "avg_win": s.get("avg_win"),
            "avg_loss": s.get("avg_loss"),
            "avg_rr": s.get("avg_rr"),
            "total_ret": port.total_return,
            "max_dd": port.max_drawdown,
            "tp": s.get("n_tp", 0), "stop": s.get("n_stop", 0),
            "time": s.get("n_time", 0),
            "rr_skip": sum(k.reason == "below_min_rr" for k in res.skipped),
        }
        if a.be:
            rows[cid]["be"] = s.get("n_breakeven", 0)
            rows[cid]["be_armed"] = s.get("n_be_armed", 0)
        for t in res.trades:
            rec = dataclasses.asdict(t)
            rec["config"] = cid
            all_trades.append(rec)

    comp = pd.DataFrame(rows).T.sort_values("expectancy", ascending=False)
    comp[["total_ret", "max_dd"]] = comp[["total_ret", "max_dd"]].astype(float)
    comp["total_ret"] = comp["total_ret"].map(lambda x: f"{x:+.1%}")
    comp["max_dd"] = comp["max_dd"].map(lambda x: f"{x:.1%}")

    bh = buy_and_hold(window, BacktestConfig(fee_rate=a.fee, slippage_rate=a.slip))

    print("\n=== EXIT-MODEL MATRIX, ranked by per-trade expectancy ===")
    print(fmt(comp))
    print(f"\nbenchmark buy & hold: {bh.total_return:+.2%} "
          f"(max drawdown {bh.max_drawdown:.2%}) over the same window")

    print(f"\n=== CONFIDENCE BUCKETS — top {a.top} configs ===")
    for cid in comp.index[: a.top]:
        b = buckets[cid].copy()
        b["note"] = b["interpretable"].map(lambda ok: "" if ok else "n<30 — IGNORE")
        print(f"\n[{cid}]")
        print(fmt(b.drop(columns=["interpretable"])))

    a.out_dir.mkdir(parents=True, exist_ok=True)
    comp_raw = pd.DataFrame(rows).T.sort_values("expectancy", ascending=False)
    comp_raw.to_csv(a.out_dir / "backtest_exits_summary.csv",
                    index_label="config")
    pd.DataFrame(all_trades).to_csv(a.out_dir / "backtest_exits_trades.csv",
                                    index=False)
    print(f"\nwritten: {a.out_dir}/backtest_exits_summary.csv, "
          f"{a.out_dir}/backtest_exits_trades.csv")
    print(BANNER)
    return 0


if __name__ == "__main__":
    sys.exit(main())
