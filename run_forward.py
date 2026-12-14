"""Forward-test runner: hourly update + summary vs the frozen baseline.

    .venv/bin/python run_forward.py           # fetch bars, log, deliver
    .venv/bin/python run_forward.py summary   # results to date vs baseline

Safe to run as often as you like: logs are append-only and keyed, so
repeated runs never duplicate entries. Cron line (7 past the hour, after
the 1h candle closes; see README):

    7 * * * * cd /Users/demeed/Desktop/trading/code/pine && \ 
        .venv/bin/python run_forward.py >> data/forward/cron.log 2>&1

The frozen config in forward/frozen.py MUST NOT change while this runs.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from backtest import summarize
from backtest.engine import Trade
from data import DataConfig, DataGapError, load_bars
from delivery import Delivery, DeliveryError, make_delivery
from forward import (ASSETS, BASELINE, CREATED, CRITERIA, FORWARD_START,
                     FROZEN_CONFIG)
from forward.card import format_forward_card
from forward.log import append_new, read_rows
from forward.replay import compute_signals, replay_asset

OUT = Path("data/forward")
SIGNALS_LOG = OUT / "signals.jsonl"
TRADES_LOG = OUT / "trades.jsonl"
STATE_FILE = OUT / "state.json"          # status snapshot, overwritten each run

_TRADE_FIELDS = [f.name for f in dataclasses.fields(Trade)]


def deliver_new_signals(new_rows: list[dict], delivery: Delivery) -> None:
    """Card every newly-logged TAKEN signal; a delivery failure is warned,
    never allowed to block outcome logging (the log already has the row)."""
    for row in new_rows:
        if row["veto"]:
            continue
        card = format_forward_card(row, ASSETS[row["asset"]]["symbol"])
        try:
            delivery.send(card)
        except DeliveryError as e:
            print(f"WARNING delivery failed ({e}); signal is logged",
                  file=sys.stderr)


def run() -> int:
    delivery = make_delivery()
    state = {"generated_at": datetime.now(timezone.utc).isoformat(),
             "assets": {}}
    for asset, kw in ASSETS.items():
        try:
            df = load_bars(DataConfig(source="ccxt", exchange="coinbase", **kw))
        except DataGapError as e:
            print(f"ABORTED {asset} — {e}", file=sys.stderr)
            return 1
        signals, trend = compute_signals(df)
        sig_rows, trade_rows, open_rows = replay_asset(asset, df, signals,
                                                       trend)
        new_sigs = append_new(SIGNALS_LOG, sig_rows, ("asset", "timestamp"))
        new_trades = append_new(TRADES_LOG, trade_rows, ("asset", "signal_ts"))
        deliver_new_signals(new_sigs, delivery)
        state["assets"][asset] = {"last_bar": str(df.index[-1]),
                                  "regime": int(trend.iloc[-1]),
                                  "open": open_rows}
        print(f"{asset}: last bar {df.index[-1]}  regime {int(trend.iloc[-1]):+d}  "
              f"+{len(new_sigs)} signals  +{len(new_trades)} trades  "
              f"open={len(open_rows)}")
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=1))
    return 0


def _stats(rows: list[dict]) -> dict:
    trades = [Trade(**{k: r[k] for k in _TRADE_FIELDS}) for r in rows]
    return summarize(trades)


def _verdict(s: dict) -> str:
    n, c = s["n"], CRITERIA
    if n >= c["min_n"]:
        exp, pf = s["expectancy"], s["profit_factor"]
        if (exp >= c["confirm"]["expectancy_gte"]
                and pf >= c["confirm"]["profit_factor_gte"]):
            return "CONFIRMS the edge"
        if (exp <= c["refute"]["expectancy_lte"]
                or pf <= c["refute"]["profit_factor_lte"]):
            return "REFUTES the edge"
        return f"INCONCLUSIVE — {c['inconclusive']}"
    if (n >= c["early_refute"]["n_gte"]
            and s["expectancy"] <= c["early_refute"]["expectancy_lte"]):
        return "EARLY REFUTE (worse than the dead mean-reversion baseline)"
    return f"TOO EARLY to judge — {c['min_n'] - n} trades to minimum sample"


def _fmt(s: dict, b: dict) -> str:
    if s["n"] == 0:
        return f"n=0     (baseline: {b['expectancy']:+.2%}/trade, "\
               f"WR {b['win_rate']:.1%}, PF {b['profit_factor']:.2f})"
    return (f"n={s['n']:<4} exp {s['expectancy']:+.2%}/trade  "
            f"WR {s['win_rate']:.1%}  PF {s['profit_factor']:.2f}   "
            f"(baseline {b['expectancy']:+.2%}, {b['win_rate']:.1%}, "
            f"{b['profit_factor']:.2f})")


def summary() -> int:
    rows = read_rows(TRADES_LOG)
    pooled = _stats(rows)
    n_sigs = len(read_rows(SIGNALS_LOG))
    print(f"FORWARD TEST — frozen fix2.5+flip + pricema veto "
          f"(created {CREATED}, counting from {FORWARD_START.date()}, "
          f"IMMUTABLE)")
    print(f"\n>>> SAMPLE: n={pooled['n']} pooled trades "
          f"(judged at n>={CRITERIA['min_n']}; early-refute check at "
          f"n>={CRITERIA['early_refute']['n_gte']}); "
          f"{n_sigs} signals logged <<<\n")
    print(f"pooled  {_fmt(pooled, BASELINE['pooled'])}")
    for asset in ASSETS:
        s = _stats([r for r in rows if r["asset"] == asset])
        print(f"{asset:<7} {_fmt(s, BASELINE[asset])}  [reported, not judged]")
    print(f"\nverdict: {_verdict(pooled)}")
    if STATE_FILE.exists():
        state = json.loads(STATE_FILE.read_text())
        print(f"\nlast run {state['generated_at']}")
        for asset, st in state["assets"].items():
            print(f"  {asset}: last bar {st['last_bar']}, "
                  f"regime {st['regime']:+d}")
            for p in st["open"]:
                tag = " [pre-start context, not counted]" if p["pre_start"] else ""
                print(f"    open {p['direction']} from {p['entry_ts']} @ "
                      f"{p['entry_price']:,.2f}, stop {p['stop_price']:,.2f}, "
                      f"unrealized {p['net_return']:+.2%}{tag}")
    return 0


def main(argv=None) -> int:
    logging.basicConfig(level=logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    args = sys.argv[1:] if argv is None else argv
    return summary() if args and args[0] == "summary" else run()


if __name__ == "__main__":
    sys.exit(main())
