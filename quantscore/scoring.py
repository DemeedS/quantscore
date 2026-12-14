"""Additive 0-10 confidence score (new layer, not in STEM).

A signal only exists when the envelope was crossed; this module then scores
the SMC confluence around it. Every factor is independent, config-weighted,
and reported in `factors_fired`, so any score can be audited by summing the
listed points. Conventions (LONG shown, shorts mirror):

  +trend_alignment   internal structure bullish or neutral (itrend != -1)
  +location          close inside the discount zone: bottom `zone_fraction`
                     of the trailing swing range [trail_dn, trail_up]
  +order_block       close at/inside an active bullish order block (either kind)
  +stretch (0..max)  linear in (lower_band - close) / ATR, full points at
                     `stretch_full_score_atr` ATRs beyond the band
  +liquidity         a recent EQL or swing low within `liquidity_max_atr` ATRs
                     below entry (support resting under the trade)
  +structure_shift   bullish internal CHoCH within `choch_lookback` bars
  -counter_trend     swing structure strongly bearish (trend == -1)
  -vol_spike         fast ATR > vol_spike_ratio * its own SMA

Final = clamp(round_half_up(sum), score_min, score_max).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

from .config import ScoreConfig
from .smc import LevelEvent, OrderBlock


@dataclass(frozen=True)
class FactorHit:
    name: str
    points: float
    detail: str


@dataclass(frozen=True)
class ScoreInputs:
    """Everything the score needs, as plain values (pure & unit-testable).

    `liquidity_levels` must already be direction-appropriate: EQLs + swing lows
    for a long, EQHs + swing highs for a short. `recent_choch_bars` likewise:
    bars of bullish internal CHoCHs for a long, bearish for a short.
    """

    direction: int              # +1 long, -1 short
    bar: int
    close: float
    band_lower: float
    band_upper: float
    atr: float                  # ATR(200) at this bar (may be NaN)
    atr_fast: float             # fast ATR for the spike penalty (may be NaN)
    atr_fast_avg: float         # SMA of the fast ATR (may be NaN)
    trend: int                  # swing structure state
    itrend: int                 # internal structure state
    trail_up: float
    trail_dn: float
    order_blocks: Sequence[OrderBlock] = field(default_factory=tuple)
    recent_choch_bars: Sequence[int] = field(default_factory=tuple)
    liquidity_levels: Sequence[LevelEvent] = field(default_factory=tuple)


@dataclass(frozen=True)
class ScoreResult:
    confidence: int
    factors: tuple[FactorHit, ...]


_TREND_LABEL = {1: "bullish", 0: "neutral", -1: "bearish"}


def _valid(x: float) -> bool:
    return not math.isnan(x)


def score_signal(inp: ScoreInputs, cfg: ScoreConfig = ScoreConfig()) -> ScoreResult:
    if inp.direction not in (1, -1):
        raise ValueError("direction must be +1 (long) or -1 (short)")
    long = inp.direction == 1
    side = "long" if long else "short"
    factors: list[FactorHit] = []

    # +trend alignment: internal structure not opposing the trade
    if (inp.itrend != -1) if long else (inp.itrend != 1):
        factors.append(FactorHit(
            "trend_alignment", cfg.trend_alignment,
            f"internal structure {_TREND_LABEL[inp.itrend]}, not opposing {side}"))

    # +location: discount (long) / premium (short) slice of the trailing range
    rng = inp.trail_up - inp.trail_dn
    if _valid(rng) and rng > 0:
        if long:
            boundary = inp.trail_dn + cfg.zone_fraction * rng
            in_zone = inp.close <= boundary
            zone = "discount"
        else:
            boundary = inp.trail_up - cfg.zone_fraction * rng
            in_zone = inp.close >= boundary
            zone = "premium"
        if in_zone:
            factors.append(FactorHit(
                "location", cfg.location,
                f"close {inp.close:.2f} inside {zone} zone (boundary {boundary:.2f})"))

    # +order block support: close at/inside an active matching-direction block
    for ob in inp.order_blocks:
        if ob.direction == inp.direction and ob.btm <= inp.close <= ob.top:
            factors.append(FactorHit(
                "order_block", cfg.order_block,
                f"inside {ob.kind} {'bullish' if long else 'bearish'} OB "
                f"[{ob.btm:.2f}, {ob.top:.2f}] from bar {ob.bar}"))
            break

    # +stretch depth beyond the band, ATR-normalized, linear, capped
    depth = (inp.band_lower - inp.close) if long else (inp.close - inp.band_upper)
    if _valid(depth) and depth > 0 and _valid(inp.atr) and inp.atr > 0:
        frac = min(1.0, depth / (cfg.stretch_full_score_atr * inp.atr))
        pts = cfg.stretch_max * frac
        if pts > 0:
            factors.append(FactorHit(
                "stretch", pts,
                f"{depth:.2f} beyond band = {depth / inp.atr:.2f} ATR"))

    # +liquidity: recent level resting just beyond the entry as support/resistance
    if _valid(inp.atr) and inp.atr > 0:
        for ev in inp.liquidity_levels:
            if ev.bar < inp.bar - cfg.liquidity_lookback:
                continue
            gap = (inp.close - ev.level) if long else (ev.level - inp.close)
            if 0 <= gap <= cfg.liquidity_max_atr * inp.atr:
                factors.append(FactorHit(
                    "liquidity", cfg.liquidity,
                    f"level {ev.level:.2f} (bar {ev.pivot_bar}) sits "
                    f"{gap:.2f} {'below' if long else 'above'} entry"))
                break

    # +structure shift: matching internal CHoCH just formed
    for b in inp.recent_choch_bars:
        if 0 <= inp.bar - b <= cfg.choch_lookback:
            factors.append(FactorHit(
                "structure_shift", cfg.structure_shift,
                f"{'bullish' if long else 'bearish'} internal CHoCH {inp.bar - b} bars ago"))
            break

    # -counter strong trend: swing structure opposes the trade
    if (inp.trend == -1) if long else (inp.trend == 1):
        factors.append(FactorHit(
            "counter_trend", cfg.counter_trend,
            f"{side} against {_TREND_LABEL[inp.trend]} swing structure"))

    # -volatility spike
    if (_valid(inp.atr_fast) and _valid(inp.atr_fast_avg) and inp.atr_fast_avg > 0
            and inp.atr_fast > cfg.vol_spike_ratio * inp.atr_fast_avg):
        factors.append(FactorHit(
            "vol_spike", cfg.vol_spike,
            f"fast ATR {inp.atr_fast:.2f} > {cfg.vol_spike_ratio} x avg {inp.atr_fast_avg:.2f}"))

    total = sum(f.points for f in factors)
    confidence = int(min(cfg.score_max, max(cfg.score_min, math.floor(total + 0.5))))
    return ScoreResult(confidence=confidence, factors=tuple(factors))
