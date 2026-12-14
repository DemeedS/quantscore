"""Frozen-config out-of-sample test: the candidate, unchanged, on unseen data.

    .venv/bin/python run_oos.py

The candidate (commit 246cc28, in-sample on 2y Alpaca BTC): fixed 2.5% stop +
min-confidence >= 4 + 6-bar time stop + R:R >= 2. It rests on 12 in-sample
trades and every filter was chosen after looking at that tape. This script
runs it BYTE-FOR-BYTE (backtest.walkforward.CANDIDATE_KWARGS) on data none of
those choices ever saw:

- older BTC (Coinbase, 2016-03 -> 2024-05-20, plus its two halves) — the
  2024-05-20 boundary is the FIRST bar the tuning run ever touched (warm-up
  included), so everything before it is clean;
- ETH over its full Coinbase range (2016-08 -> now) — different asset, never
  used for any decision.

The original in-sample window (Alpaca, 2024-07-12 18:00 -> 2026-07-11 18:00)
is re-run last as the degradation baseline. Both cost tiers per slice. A bad
number here is the finding, not a bug: NOTHING in this file may be tuned to
an outcome.
"""

from __future__ import annotations

import dataclasses
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from backtest import BacktestConfig, buy_and_hold, portfolio_equity, simulate, summarize
from backtest.walkforward import CANDIDATE_KWARGS, COST_TIERS, signals_between
from data import DataConfig, DataGapError, load_bars
from quantscore import analyze

BANNER = """
================================ FROZEN CONFIG =================================
Config selection happened ONCE, in-sample, before this run. Nothing here was
chosen on this data. Slices with n < 30 trades are anecdotes — flagged.
Signals remain not golden-master validated (that caveat applies everywhere).
================================================================================"""

# (label, frame key, analysis window [start, end) as UTC timestamps; None = data end)
SLICES = [
    ("BTC-old full   2016-03 -> 2024-05", "btc", "2016-03-01", "2024-05-20"),
    ("BTC-old half-1 2016-03 -> 2020-04", "btc", "2016-03-01", "2020-04-01"),
    ("BTC-old half-2 2020-04 -> 2024-05", "btc", "2020-04-01", "2024-05-20"),
    ("ETH    full    2016-08 -> now", "eth", "2016-08-01", None),
    ("BTC IN-SAMPLE (baseline, Alpaca)", "btc_is", "2024-07-12 18:00", None),
]

PCT = ["win_rate", "avg_win", "avg_loss", "expectancy", "total_ret", "max_dd", "bh_ret"]


def load_frames() -> dict[str, pd.DataFrame]:
    coinbase = dict(source="ccxt", exchange="coinbase")
    return {
        "btc": load_bars(DataConfig(symbol="BTC/USD", start=datetime(2016, 3, 1),
                                    **coinbase)),
        "eth": load_bars(DataConfig(symbol="ETH/USD", start=datetime(2016, 8, 1),
                                    **coinbase)),
        # the exact tuning window: end snapped as the 2026-07-11 run snapped it
        "btc_is": load_bars(DataConfig(source="alpaca", symbol="BTC/USD",
                                       start=datetime(2024, 7, 12, 18),
                                       end=datetime(2026, 7, 11, 18))),
    }


def run_slice(df: pd.DataFrame, signals: list, start: pd.Timestamp,
              end: pd.Timestamp, cfg: BacktestConfig) -> tuple[dict, list]:
    sliced = df[df.index < end]
    window = sliced[sliced.index >= start]
    sigs = signals_between(signals, start, end)
    res = simulate(sliced, sigs, cfg)
    s = summarize(res.trades)
    port = portfolio_equity(res.trades, cfg, start_ts=window.index[0])
    bh = buy_and_hold(window, cfg)
    return {
        "n": s["n"],
        "flag": "" if s["n"] >= 30 else "n<30!",
        "win_rate": s.get("win_rate"),
        "avg_win": s.get("avg_win"),
        "avg_loss": s.get("avg_loss"),
        "expectancy": s.get("expectancy"),
        "exp_R": s.get("expectancy_r"),
        "pf": s.get("profit_factor"),
        "total_ret": port.total_return,
        "max_dd": port.max_drawdown,
        "bh_ret": bh.total_return,
        "eod": s.get("n_eod", 0),
        "signals": len(sigs),
    }, res.trades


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
    print(BANNER)
    print(f"\ncandidate  {CANDIDATE_KWARGS}")
    try:
        frames = load_frames()
    except DataGapError as e:
        print(f"\nABORTED — {e}", file=sys.stderr)
        return 1

    signals = {key: analyze(f).signals for key, f in frames.items()}
    for key, f in frames.items():
        print(f"data       {key}: {len(f)} bars {f.index[0]} -> {f.index[-1]}")

    rows = {}
    trade_logs = []
    for label, key, start, end in SLICES:
        df = frames[key]
        start_ts = pd.Timestamp(start, tz="UTC")
        end_ts = (pd.Timestamp(end, tz="UTC") if end
                  else df.index[-1] + pd.Timedelta(hours=1))
        for tier, costs in COST_TIERS.items():
            cfg = BacktestConfig(**CANDIDATE_KWARGS, **costs)
            rows[(label, tier)], trades = run_slice(df, signals[key], start_ts,
                                                    end_ts, cfg)
            for t in trades:
                rec = dataclasses.asdict(t)
                rec["slice"], rec["tier"] = label, tier
                trade_logs.append(rec)

    table = pd.DataFrame(rows).T
    table.index.names = ["slice", "tier"]
    print("\n=== FROZEN CANDIDATE, PER SLICE ===")
    print(fmt(table))

    out = Path("data")
    table.to_csv(out / "oos_frozen_summary.csv")
    pd.DataFrame(trade_logs).to_csv(out / "oos_frozen_trades.csv", index=False)
    print(f"\nwritten: {out}/oos_frozen_summary.csv, {out}/oos_frozen_trades.csv")
    print(BANNER)
    return 0


if __name__ == "__main__":
    sys.exit(main())
