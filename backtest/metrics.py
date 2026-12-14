"""Metrics: per-trade statistics, portfolio equity, benchmark, buckets.

Two deliberately separate layers:

1. TRADE layer (`summarize`, `confidence_buckets`) — sizing-independent
   per-trade returns. This is where "does the confidence score predict
   wins?" gets answered; bet size cannot distort it.
2. PORTFOLIO layer (`portfolio_equity`) — applies risk sizing (flat or
   confidence-banded) to the same trades: equity curve, total return, max
   drawdown. Position notional is capped at equity (no leverage).

Buckets with n < MIN_INTERPRETABLE_N are flagged: a win rate on 6 trades is
an anecdote, not a statistic.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import BacktestConfig
from .engine import Trade

CONFIDENCE_BUCKETS = ((0, 1), (2, 3), (4, 5), (6, 7), (8, 10))
MIN_INTERPRETABLE_N = 30


def summarize(trades: list[Trade]) -> dict:
    """Sizing-independent stats over net per-trade returns."""
    n = len(trades)
    if n == 0:
        return {"n": 0}
    rets = np.array([t.net_return for t in trades])
    rs = np.array([t.r_multiple for t in trades])
    wins, losses = rets[rets > 0], rets[rets <= 0]
    gross_win, gross_loss = wins.sum(), -losses.sum()
    return {
        "n": n,
        "win_rate": len(wins) / n,
        "avg_win": wins.mean() if len(wins) else 0.0,
        "avg_loss": losses.mean() if len(losses) else 0.0,
        "expectancy": rets.mean(),              # mean net return per trade
        "expectancy_r": np.nanmean(rs),         # mean R-multiple
        "profit_factor": (gross_win / gross_loss if gross_loss > 0
                          else float("inf")),
        "avg_rr": (np.mean([t.rr for t in trades if not np.isnan(t.rr)])
                   if any(not np.isnan(t.rr) for t in trades) else float("nan")),
        "n_tp": sum(t.exit_reason == "tp" for t in trades),
        "n_stop": sum(t.exit_reason == "stop" for t in trades),
        "n_time": sum(t.exit_reason == "time" for t in trades),
        "n_breakeven": sum(t.exit_reason == "breakeven" for t in trades),
        "n_trail": sum(t.exit_reason == "trail" for t in trades),
        "n_replaced": sum(t.exit_reason == "replaced" for t in trades),
        "n_be_armed": sum(t.be_armed for t in trades),
        "n_eod": sum(t.exit_reason == "end_of_data" for t in trades),
        "n_ambiguous": sum(t.ambiguous_bar for t in trades),
        "n_stop_fallback": sum(t.stop_source == "atr_fallback" for t in trades),
    }


@dataclass(frozen=True)
class PortfolioResult:
    equity: pd.Series          # equity after each closed trade (plus start point)
    total_return: float
    max_drawdown: float        # peak-to-trough fraction, >= 0
    n_taken: int               # trades with a nonzero risk allocation
    n_zero_sized: int          # trades the sizing policy declined


def portfolio_equity(trades: list[Trade], cfg: BacktestConfig,
                     start_ts=None) -> PortfolioResult:
    equity = cfg.initial_equity
    points = {start_ts if start_ts is not None else 0: equity}
    n_taken = n_zero = 0
    for t in trades:
        frac = cfg.risk_for(t.confidence)
        if frac <= 0:
            n_zero += 1
            continue
        risk_per_unit = abs(t.entry_price - t.stop_price)
        units = equity * frac / risk_per_unit
        units = min(units, equity / t.entry_price)   # no leverage
        equity += units * t.net_pnl_per_unit
        points[t.exit_ts] = equity
        n_taken += 1
    curve = pd.Series(points)
    running_max = curve.cummax()
    return PortfolioResult(
        equity=curve,
        total_return=equity / cfg.initial_equity - 1.0,
        max_drawdown=float((1.0 - curve / running_max).max()),
        n_taken=n_taken,
        n_zero_sized=n_zero,
    )


def buy_and_hold(df: pd.DataFrame, cfg: BacktestConfig) -> PortfolioResult:
    """Benchmark: all-in at the first bar's open (slipped + fee), hold,
    sell at the last bar's close (slipped + fee). Marked to market on closes."""
    entry = df["open"].iloc[0] * (1 + cfg.slippage_rate)
    exit_ = df["close"].iloc[-1] * (1 - cfg.slippage_rate)
    units = cfg.initial_equity * (1 - cfg.fee_rate) / entry
    curve = units * df["close"]
    curve.iloc[-1] = units * exit_ * (1 - cfg.fee_rate)
    running_max = curve.cummax()
    return PortfolioResult(
        equity=curve,
        total_return=float(curve.iloc[-1] / cfg.initial_equity - 1.0),
        max_drawdown=float((1.0 - curve / running_max).max()),
        n_taken=1,
        n_zero_sized=0,
    )


def confidence_buckets(trades: list[Trade]) -> pd.DataFrame:
    """THE key table: per-trade performance grouped by confidence score.
    `interpretable` is False when n < 30 — do not read anything into those."""
    rows = []
    for lo, hi in CONFIDENCE_BUCKETS:
        sub = [t for t in trades if lo <= t.confidence <= hi]
        s = summarize(sub)
        rows.append({
            "bucket": f"{lo}-{hi}",
            "n": s["n"],
            "interpretable": s["n"] >= MIN_INTERPRETABLE_N,
            "win_rate": s.get("win_rate", float("nan")),
            "avg_win": s.get("avg_win", float("nan")),
            "avg_loss": s.get("avg_loss", float("nan")),
            "expectancy": s.get("expectancy", float("nan")),
            "expectancy_r": s.get("expectancy_r", float("nan")),
        })
    return pd.DataFrame(rows).set_index("bucket")
