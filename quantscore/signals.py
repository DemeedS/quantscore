"""Signal orchestration: OHLCV DataFrame in -> scored Signal objects out.

Pure computation, no I/O. The per-bar loop drives the SMC engine and, on bars
where the envelope was crossed, snapshots the engine state into ScoreInputs.
Signals are evaluated on completed bars only: a cross is final at bar close,
and `entry` is the close of the signal bar. The opposite envelope band is the
take-profit boundary (upper for longs, lower for shorts).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from .config import QuantScoreConfig
from .envelope import compute_envelope, envelope_signals
from .scoring import FactorHit, ScoreInputs, score_signal
from .smc import OrderBlock, SMCEngine, wilder_atr

_TREND_LABEL = {1: "bullish", 0: "neutral", -1: "bearish"}
_DIRECTION_LABEL = {1: "long", -1: "short", 0: "flat"}


@dataclass(frozen=True)
class TrendState:
    swing: str     # 'bullish' | 'neutral' | 'bearish'
    internal: str


@dataclass(frozen=True)
class Signal:
    timestamp: object
    direction: str                            # 'long' | 'short' | 'flat'
    entry: float                              # close of the signal bar
    envelope_upper: float                     # TP boundary for longs
    envelope_lower: float                     # TP boundary for shorts
    nearest_order_block: Optional[OrderBlock]
    trend_state: TrendState
    confidence_0_10: int
    factors_fired: tuple[FactorHit, ...]


@dataclass(frozen=True)
class QuantScoreResult:
    frame: pd.DataFrame        # per-bar diagnostics (bands, direction, score, state)
    signals: list[Signal]      # one entry per envelope-cross bar
    engine: SMCEngine          # final SMC state (advanced access)


def _extract_ohlc(df: pd.DataFrame):
    cols = {c.lower(): c for c in df.columns}
    missing = [k for k in ("open", "high", "low", "close") if k not in cols]
    if missing:
        raise ValueError(f"DataFrame is missing OHLC columns: {missing}")
    o = df[cols["open"]].to_numpy(dtype=float)
    h = df[cols["high"]].to_numpy(dtype=float)
    l = df[cols["low"]].to_numpy(dtype=float)
    c = df[cols["close"]].to_numpy(dtype=float)
    if isinstance(df.index, pd.DatetimeIndex):
        ts = df.index
    elif "timestamp" in cols:
        ts = pd.Index(df[cols["timestamp"]])
    elif "time" in cols:
        ts = pd.Index(df[cols["time"]])
    else:
        ts = df.index
    return o, h, l, c, ts


def nearest_order_block(obs: Sequence[OrderBlock], direction: int, close: float) -> Optional[OrderBlock]:
    """Closest active matching-direction block: distance 0 if close is inside,
    otherwise the gap to the nearer edge. Ties go to the earlier entry in
    `obs` (lists are newest-first)."""
    best = None
    best_dist = np.inf
    for ob in obs:
        if ob.direction != direction:
            continue
        if ob.btm <= close <= ob.top:
            dist = 0.0
        else:
            dist = min(abs(close - ob.top), abs(close - ob.btm))
        if dist < best_dist:
            best, best_dist = ob, dist
    return best


def analyze(df: pd.DataFrame, config: QuantScoreConfig = QuantScoreConfig()) -> QuantScoreResult:
    o, h, l, c, ts = _extract_ohlc(df)
    n = len(c)

    env = compute_envelope(c, config.envelope)
    direction = envelope_signals(c, env)

    atr_fast = wilder_atr(h, l, c, config.score.vol_atr_window)
    atr_fast_avg = (
        pd.Series(atr_fast)
        .rolling(config.score.vol_avg_window, min_periods=config.score.vol_avg_window)
        .mean()
        .to_numpy()
    )

    engine = SMCEngine(o, h, l, c, config.smc)
    signals: list[Signal] = []
    confidence = np.full(n, np.nan)

    for t in range(n):
        engine.update(t)
        d = int(direction[t])
        if d == 0:
            continue
        active_obs = tuple(engine.internal_obs) + tuple(engine.swing_obs)
        if d == 1:
            liquidity = tuple(engine.eql_events) + tuple(engine.swing_btm_events)
            choch_bars = tuple(engine.bull_ichoch_bars)
        else:
            liquidity = tuple(engine.eqh_events) + tuple(engine.swing_top_events)
            choch_bars = tuple(engine.bear_ichoch_bars)
        result = score_signal(
            ScoreInputs(
                direction=d,
                bar=t,
                close=c[t],
                band_lower=env.lower[t],
                band_upper=env.upper[t],
                atr=engine.atr[t],
                atr_fast=atr_fast[t],
                atr_fast_avg=atr_fast_avg[t],
                trend=engine.trend,
                itrend=engine.itrend,
                trail_up=engine.trail_up,
                trail_dn=engine.trail_dn,
                order_blocks=active_obs,
                recent_choch_bars=choch_bars,
                liquidity_levels=liquidity,
            ),
            config.score,
        )
        confidence[t] = result.confidence
        signals.append(Signal(
            timestamp=ts[t],
            direction=_DIRECTION_LABEL[d],
            entry=float(c[t]),
            envelope_upper=float(env.upper[t]),
            envelope_lower=float(env.lower[t]),
            nearest_order_block=nearest_order_block(active_obs, d, c[t]),
            trend_state=TrendState(swing=_TREND_LABEL[engine.trend],
                                   internal=_TREND_LABEL[engine.itrend]),
            confidence_0_10=result.confidence,
            factors_fired=result.factors,
        ))

    frame = pd.DataFrame(
        {
            "close": c,
            "nwe": env.out,
            "upper": env.upper,
            "lower": env.lower,
            "direction": direction,
            "confidence": confidence,
            "trend": engine.trend_arr,
            "itrend": engine.itrend_arr,
            "trail_up": engine.trail_up_arr,
            "trail_dn": engine.trail_dn_arr,
            "atr": engine.atr,
        },
        index=df.index,
    )
    return QuantScoreResult(frame=frame, signals=signals, engine=engine)


def latest_signal(df: pd.DataFrame, config: QuantScoreConfig = QuantScoreConfig()) -> Signal:
    """Signal for the most recent completed bar; direction 'flat' (confidence 0,
    no factors) when the envelope was not crossed on that bar."""
    result = analyze(df, config)
    t = len(df) - 1
    if result.frame["direction"].iloc[t] != 0:
        return result.signals[-1]
    o, h, l, c, ts = _extract_ohlc(df)
    engine = result.engine
    return Signal(
        timestamp=ts[t],
        direction="flat",
        entry=float(c[t]),
        envelope_upper=float(result.frame["upper"].iloc[t]),
        envelope_lower=float(result.frame["lower"].iloc[t]),
        nearest_order_block=None,
        trend_state=TrendState(swing=_TREND_LABEL[engine.trend],
                               internal=_TREND_LABEL[engine.itrend]),
        confidence_0_10=0,
        factors_fired=(),
    )
