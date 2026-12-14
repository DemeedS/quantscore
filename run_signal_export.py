"""Export all QuantScore signals in a window as rich CSV for golden-master validation.

    .venv/bin/python run_signal_export.py                # default: 22 Jun - 4 Jul 2026
    .venv/bin/python run_signal_export.py --start 2026-06-01 --end 2026-07-10

Fetches Bybit BTCUSDT (spot) by default, fallback to Coinbase BTC-USD if geo-blocked.
Chart is UTC+3; we report timestamps in UTC (user aligns). Signals not yet validated
against bar-exact golden-master (pending TradingView chart CSV).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from data import DataConfig, DataGapError, load_bars
from quantscore import analyze

logger = logging.getLogger("signal_export")

# Default analysis window (chart screenshots cover 22 Jun – 4 Jul 2026).
DEFAULT_START = datetime(2026, 6, 22, 0, 0, tzinfo=timezone.utc)
DEFAULT_END = datetime(2026, 7, 4, 23, 59, tzinfo=timezone.utc)

# Warmup needed before the analysis window (envelope ~998 bars).
WARMUP_BARS = 1100
BAR_DELTA = timedelta(hours=1)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--start",
        type=lambda s: datetime.fromisoformat(s).replace(tzinfo=timezone.utc),
        default=DEFAULT_START,
        help=f"analysis window start (default: {DEFAULT_START.isoformat()})",
    )
    p.add_argument(
        "--end",
        type=lambda s: datetime.fromisoformat(s).replace(tzinfo=timezone.utc),
        default=DEFAULT_END,
        help=f"analysis window end (default: {DEFAULT_END.isoformat()})",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data"),
        help="output directory for CSV",
    )
    p.add_argument(
        "--no-fallback",
        action="store_true",
        help="fail immediately if Bybit is unreachable (no Coinbase fallback)",
    )
    return p.parse_args(argv)


def fetch_data(start: datetime, end: datetime, no_fallback: bool = False) -> tuple[
    pd.DataFrame, str
]:
    """Fetch OHLCV data with Bybit-first, Coinbase-fallback strategy.
    Returns (DataFrame, source_label)."""
    fetch_start = start - WARMUP_BARS * BAR_DELTA

    # Try Bybit first
    try:
        logger.info("Fetching Bybit BTCUSDT (spot)...")
        cfg = DataConfig(
            source="ccxt",
            exchange="bybit",
            symbol="BTC/USDT",
            timeframe="1h",
            start=fetch_start,
            end=end,
            cache_dir=Path("data/cache"),
        )
        df = load_bars(cfg)
        return df, "Bybit BTCUSDT (spot)"
    except Exception as e:
        logger.warning(f"Bybit failed: {type(e).__name__}: {e}")
        if no_fallback:
            logger.error("--no-fallback set, aborting")
            raise
        logger.warning("⚠️  FALLBACK: Attempting Coinbase BTC-USD (note: USD not USDT; marginal signal drift possible)")
        try:
            cfg = DataConfig(
                source="ccxt",
                exchange="coinbase",
                symbol="BTC/USD",
                timeframe="1h",
                start=fetch_start,
                end=end,
                cache_dir=Path("data/cache"),
            )
            df = load_bars(cfg)
            return df, "Coinbase BTC-USD (PROXY — not USDT)"
        except Exception as e2:
            logger.error(f"Coinbase also failed: {type(e2).__name__}: {e2}")
            logger.error("Cannot fetch data from either Bybit or Coinbase.")
            raise


def export_signals(
    df: pd.DataFrame,
    start: datetime,
    end: datetime,
    source_label: str,
    out_dir: Path,
) -> None:
    """Analyze data, filter signals to window, export CSV + print summary."""
    logger.info("Running QuantScore analysis (non-repaint)...")
    result = analyze(df)

    # Filter signals to the analysis window
    window_sigs = [s for s in result.signals if start <= s.timestamp <= end]
    n_long = sum(1 for s in window_sigs if s.direction == "long")
    n_short = sum(1 for s in window_sigs if s.direction == "short")

    print("\n" + "=" * 80)
    print("SIGNAL EXPORT FOR GOLDEN-MASTER VALIDATION")
    print("=" * 80)
    print(f"Data source:  {source_label}")
    print(f"Analysis window: {start.isoformat()} → {end.isoformat()} UTC")
    print(f"  (Chart timezone UTC+3; timestamps reported in UTC)")
    print(f"Total signals in window: {len(window_sigs)} ({n_long} long, {n_short} short)")
    print()

    if not window_sigs:
        print("No signals in the window.")
        return

    # Build summary table for console output
    table_rows = []
    for sig in window_sigs:
        factors_str = ", ".join(
            f"{f.name}({f.points:+.1f})"
            for f in sig.factors_fired
        ) if sig.factors_fired else "—"
        table_rows.append({
            "timestamp": sig.timestamp.isoformat(),
            "direction": sig.direction.upper(),
            "confidence": sig.confidence_0_10,
            "entry": f"{sig.entry:.2f}",
            "tp_band": (sig.envelope_upper if sig.direction == "long" else sig.envelope_lower),
            "tp_band_fmt": f"{sig.envelope_upper:.2f}" if sig.direction == "long" else f"{sig.envelope_lower:.2f}",
            "factors": factors_str,
        })

    # Print console table
    print("Signal List:")
    print("-" * 80)
    print(f"{'Timestamp':<27} {'Dir':<6} {'Conf':<5} {'Entry':<12} {'TP Band':<12} {'Factors':<35}")
    print("-" * 80)
    for row in table_rows:
        print(f"{row['timestamp']:<27} {row['direction']:<6} {row['confidence']:<5} "
              f"{row['entry']:<12} {row['tp_band_fmt']:<12} {row['factors']:<35}")
    print()

    # Build CSV with rich fields
    csv_rows = []
    for sig in window_sigs:
        ob_info = None
        if sig.nearest_order_block:
            ob_info = json.dumps({
                "top": sig.nearest_order_block.top,
                "btm": sig.nearest_order_block.btm,
                "direction": "bullish" if sig.nearest_order_block.direction == 1 else "bearish",
            })
        factors_list = [
            {
                "name": f.name,
                "points": f.points,
                "detail": f.detail,
            }
            for f in sig.factors_fired
        ]
        csv_rows.append({
            "timestamp": sig.timestamp.isoformat(),
            "direction": sig.direction,
            "entry_price": sig.entry,
            "confidence_0_10": sig.confidence_0_10,
            "envelope_upper": sig.envelope_upper,
            "envelope_lower": sig.envelope_lower,
            "nearest_order_block": ob_info,
            "trend_swing": sig.trend_state.swing,
            "trend_internal": sig.trend_state.internal,
            "factors_fired": json.dumps(factors_list),
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "backtest_signals_golden.csv"
    csv_df = pd.DataFrame(csv_rows)
    csv_df.to_csv(csv_path, index=False)
    print(f"Written: {csv_path.resolve()}")
    print("=" * 80)


def main(argv=None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    a = parse_args(argv)

    try:
        df, source_label = fetch_data(a.start, a.end, no_fallback=a.no_fallback)
    except (DataGapError, Exception) as e:
        logger.error(f"Data fetch failed: {e}")
        return 1

    try:
        export_signals(df, a.start, a.end, source_label, a.out_dir)
    except Exception as e:
        logger.error(f"Export failed: {e}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
