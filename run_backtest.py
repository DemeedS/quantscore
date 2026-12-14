"""Backtest run: pipeline -> QuantScore -> all three stop methods -> report.

    .venv/bin/python run_backtest.py                  # Alpaca BTC/USD 1h, ~2y
    .venv/bin/python run_backtest.py --min-conf 4     # confidence filter

Writes per stop method: data/backtest_trades_<method>.csv and
data/backtest_equity_<method>.csv.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from backtest import (STOP_METHODS, BacktestConfig, buy_and_hold,
                      confidence_buckets, portfolio_equity, simulate,
                      summarize)
from data import DataConfig, DataGapError, load_bars
from quantscore import analyze

BANNER = """
================================ READ ME FIRST ================================
Signals are UNVALIDATED (golden-master pending) — these numbers measure the
plumbing and the SHAPE of the strategy, not a real edge. And this is a single
in-sample backtest: optimistic by construction. Real validation needs
out-of-sample + forward testing.
================================================================================"""

PCT = ["win_rate", "avg_win", "avg_loss", "expectancy"]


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
    p.add_argument("--risk", type=float, default=0.01)
    p.add_argument("--out-dir", type=Path, default=Path("data"))
    return p.parse_args(argv)


def fmt(df: pd.DataFrame) -> str:
    df = df.copy()
    for col in df.columns:
        if col in PCT:
            df[col] = df[col].map(lambda x: f"{x:+.2%}" if pd.notna(x) else "—")
        elif df[col].dtype == float:
            df[col] = df[col].map(lambda x: f"{x:+.2f}" if pd.notna(x) else "—")
    return df.to_string()


def main(argv=None) -> int:
    logging.basicConfig(level=logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    a = parse_args(argv)
    data_cfg = DataConfig(source=a.source, symbol=a.symbol, exchange=a.exchange,
                          timeframe=a.timeframe, start=a.start, end=a.end,
                          cache_dir=a.cache_dir)
    _, analysis_start, _ = data_cfg.resolve_window()

    try:
        df = load_bars(data_cfg)
    except DataGapError as e:
        print(f"\nABORTED — {e}", file=sys.stderr)
        return 1

    signals = [s for s in analyze(df).signals
               if s.timestamp >= pd.Timestamp(analysis_start)]
    window = df.loc[pd.Timestamp(analysis_start):]

    print(BANNER)
    print(f"\nwindow   {window.index[0]} -> {window.index[-1]}"
          f"  ({len(window)} bars, {len(signals)} signals)")
    print(f"costs    fee {a.fee:.3%}/side, slippage {a.slip:.3%} on market fills")
    print(f"policy   in-position: {a.policy}; min confidence: {a.min_conf}; "
          f"risk/trade: {a.risk:.1%} of equity")

    comparison_rows = {}
    buckets_by_method = {}
    a.out_dir.mkdir(parents=True, exist_ok=True)

    for method in STOP_METHODS:
        cfg = BacktestConfig(fee_rate=a.fee, slippage_rate=a.slip,
                             stop_method=method, on_signal_while_open=a.policy,
                             min_confidence=a.min_conf, risk_per_trade=a.risk)
        res = simulate(df, signals, cfg)
        s = summarize(res.trades)
        port = portfolio_equity(res.trades, cfg, start_ts=window.index[0])
        buckets_by_method[method] = confidence_buckets(res.trades)

        comparison_rows[method] = {
            "trades": s["n"],
            "win_rate": s.get("win_rate"),
            "avg_win": s.get("avg_win"),
            "avg_loss": s.get("avg_loss"),
            "expectancy": s.get("expectancy"),
            "exp_R": s.get("expectancy_r"),
            "profit_factor": s.get("profit_factor"),
            "total_return": port.total_return,
            "max_dd": port.max_drawdown,
            "tp/stop/eod": f"{s.get('n_tp', 0)}/{s.get('n_stop', 0)}/{s.get('n_eod', 0)}",
            "ambig": s.get("n_ambiguous", 0),
            "ob_fallback": s.get("n_stop_fallback", 0),
            "skipped_in_pos": sum(k.reason == "in_position" for k in res.skipped),
        }

        trades_df = pd.DataFrame([dataclasses.asdict(t) for t in res.trades])
        trades_df.to_csv(a.out_dir / f"backtest_trades_{method}.csv", index=False)
        port.equity.rename("equity").to_csv(
            a.out_dir / f"backtest_equity_{method}.csv",
            index_label="timestamp")

    comp = pd.DataFrame(comparison_rows).T
    comp[["total_return", "max_dd"]] = comp[["total_return", "max_dd"]].astype(float)
    comp["total_return"] = comp["total_return"].map(lambda x: f"{x:+.2%}")
    comp["max_dd"] = comp["max_dd"].map(lambda x: f"{x:.2%}")

    bh = buy_and_hold(window, BacktestConfig(fee_rate=a.fee, slippage_rate=a.slip))

    print("\n=== STOP-METHOD COMPARISON (pick empirically, by expectancy) ===")
    print(fmt(comp))
    print(f"\nbenchmark buy & hold: {bh.total_return:+.2%} "
          f"(max drawdown {bh.max_drawdown:.2%}) over the same window")

    print("\n=== CONFIDENCE BUCKETS — does the score predict wins? ===")
    for method, b in buckets_by_method.items():
        b = b.copy()
        b["note"] = b["interpretable"].map(lambda ok: "" if ok else "n<30 — IGNORE")
        print(f"\n[{method}]")
        print(fmt(b.drop(columns=["interpretable"])))

    print(f"\ntrade logs + equity curves written to {a.out_dir}/backtest_*.csv")
    print(BANNER)
    return 0


if __name__ == "__main__":
    sys.exit(main())
