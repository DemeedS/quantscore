"""Smoke-test run: data pipeline -> QuantScore -> data/signals.csv + summary.

    .venv/bin/python run_signals.py                    # Alpaca BTC/USD 1h, ~2y
    .venv/bin/python run_signals.py --source ccxt --exchange bybit \
        --symbol BTC/USDT:USDT --start 2025-01-01     # golden-master feed

This validates DATA AND PLUMBING ONLY. The signals' predictive quality is
unproven until the golden-master tests pass — do not draw conclusions from
the numbers this prints.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd

from data import DataConfig, DataGapError, load_bars
from quantscore import analyze


def parse_args(argv=None) -> tuple[DataConfig, Path]:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--source", default="alpaca", choices=["alpaca", "ccxt"])
    p.add_argument("--symbol", default="BTC/USD")
    p.add_argument("--exchange", default=None, help="ccxt only, e.g. bybit")
    p.add_argument("--timeframe", default="1h")
    p.add_argument("--start", type=datetime.fromisoformat, default=None,
                   help="analysis start (ISO date); default: end - 2 years")
    p.add_argument("--end", type=datetime.fromisoformat, default=None,
                   help="analysis end (ISO date); default: now")
    p.add_argument("--out", type=Path, default=Path("data/signals.csv"))
    p.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    p.add_argument("--max-gap", type=float, default=0.01)
    a = p.parse_args(argv)
    cfg = DataConfig(source=a.source, symbol=a.symbol, exchange=a.exchange,
                     timeframe=a.timeframe, start=a.start, end=a.end,
                     max_gap_fraction=a.max_gap, cache_dir=a.cache_dir)
    return cfg, a.out


def signals_to_frame(signals) -> pd.DataFrame:
    rows = []
    for s in signals:
        ob = s.nearest_order_block
        rows.append({
            "timestamp": s.timestamp,
            "direction": s.direction,
            "entry": s.entry,
            "envelope_upper": s.envelope_upper,
            "envelope_lower": s.envelope_lower,
            "trend_swing": s.trend_state.swing,
            "trend_internal": s.trend_state.internal,
            "confidence_0_10": s.confidence_0_10,
            "ob_top": ob.top if ob else None,
            "ob_btm": ob.btm if ob else None,
            "ob_bar": ob.bar if ob else None,
            "ob_kind": ob.kind if ob else None,
            "factors_fired": json.dumps(
                [{"name": f.name, "points": f.points, "detail": f.detail}
                 for f in s.factors_fired]
            ),
        })
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")
    cfg, out_path = parse_args(argv)
    _, analysis_start, _ = cfg.resolve_window()

    try:
        df = load_bars(cfg)
    except DataGapError as e:
        print(f"\nABORTED — {e}", file=sys.stderr)
        return 1

    result = analyze(df)

    # -- warm-up sanity: the envelope is NaN for ~998 bars, so no signal can
    # exist there. Verify rather than trust.
    warmup_end_998 = df.index[min(997, len(df) - 1)]
    inside_warmup = [s for s in result.signals if s.timestamp <= warmup_end_998]
    assert not inside_warmup, f"IMPOSSIBLE: {len(inside_warmup)} signals in warm-up"

    in_window = [s for s in result.signals
                 if s.timestamp >= pd.Timestamp(analysis_start)]
    pre_window = len(result.signals) - len(in_window)

    frame = signals_to_frame(in_window)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_path, index=False)

    dirs = Counter(s.direction for s in in_window)
    conf = Counter(s.confidence_0_10 for s in in_window)

    print("\n=== QuantScore smoke run ===")
    print(f"source          {cfg.source}"
          + (f" ({cfg.exchange})" if cfg.exchange else "") + f"  {cfg.symbol}  {cfg.timeframe}")
    print(f"bars fetched    {len(df)}  ({df.index[0]} -> {df.index[-1]})")
    print(f"analysis window {analysis_start} -> {df.index[-1]}")
    print(f"warm-up check   OK — 0 signals in first 998 bars"
          f" ({pre_window} pre-window signals excluded from CSV)")
    print(f"signals         {len(in_window)}  (long {dirs.get('long', 0)} / "
          f"short {dirs.get('short', 0)})")
    print("confidence      " + "  ".join(f"{k}:{conf[k]}" for k in sorted(conf)))
    print(f"written         {out_path}  ({len(frame)} rows)")
    print("\nNOTE: plumbing validation only — signal quality is unproven until "
          "golden-master passes.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
