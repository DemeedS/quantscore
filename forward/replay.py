"""Replay: the validated backtest engine IS the outcome tracker.

Each run recomputes signals on the full frame (proven truncation-invariant
by tests/test_no_lookahead.py) and re-simulates the frozen config from the
start of history, so the position state at FORWARD_START is exactly the
frozen backtest's state and every completed trade is bit-reproducible —
no hand-built exit tracking to get subtly wrong. Rows are then filtered to
signal_ts >= FORWARD_START. An 'end_of_data' exit is an OPEN position:
reported separately, never logged as an outcome.
"""

from __future__ import annotations

import dataclasses

import pandas as pd

from backtest import BacktestConfig, simulate
from backtest.trendfilter import trend_price_ma, veto_by_series
from backtest.walkforward import flip_signals
from quantscore import Signal, analyze

from .frozen import FORWARD_START, FROZEN_CONFIG


def compute_signals(df: pd.DataFrame) -> tuple[list[Signal], pd.Series]:
    """(flipped signals, per-bar pricema trend) for the full frame."""
    return flip_signals(analyze(df).signals), trend_price_ma(df["close"])


def _veto_reason(direction: str, regime: int) -> str:
    """'' = taken; otherwise why the frozen veto skipped it."""
    if regime == (1 if direction == "long" else -1):
        return ""
    return "unknown_regime" if regime == 0 else "counter_trend"


def replay_asset(asset: str, df: pd.DataFrame, signals: list[Signal],
                 trend: pd.Series, cfg: BacktestConfig = FROZEN_CONFIG,
                 start: pd.Timestamp = FORWARD_START,
                 ) -> tuple[list[dict], list[dict], list[dict]]:
    """-> (signal_rows, completed_trade_rows, open_position_rows).

    signal_rows: EVERY signal from `start` on, taken or vetoed, with the
    regime state and the frozen stop distance (indicative — the real stop
    derives from the next-bar fill). trade_rows: completed forward trades.
    open rows: positions still running (any age; pre-start ones are context
    from the frozen backtest, flagged and never counted).
    """
    aligned = veto_by_series(signals, trend)
    res = simulate(df, aligned, cfg)

    signal_rows = []
    for s in signals:
        if s.timestamp < start:
            continue
        regime = int(trend.loc[s.timestamp])
        sign = -1 if s.direction == "long" else 1
        signal_rows.append({
            "timestamp": str(s.timestamp), "asset": asset,
            "direction": s.direction, "entry_ref": s.entry,
            "stop_indicative": s.entry * (1 + sign * cfg.fixed_pct),
            "target": "none (stop-and-reverse)", "regime": regime,
            "veto": _veto_reason(s.direction, regime),
        })

    trade_rows, open_rows = [], []
    for t in res.trades:
        row = {k: str(v) if isinstance(v, pd.Timestamp) else v
               for k, v in dataclasses.asdict(t).items()}
        row["asset"] = asset
        if t.exit_reason == "end_of_data":
            row["pre_start"] = bool(t.signal_ts < start)
            open_rows.append(row)
        elif t.signal_ts >= start:
            trade_rows.append(row)
    return signal_rows, trade_rows, open_rows
