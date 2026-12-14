"""Pluggable stop-loss methods.

Each method maps (signal, entry_price, atr) -> (stop_price, source_tag).
The tag records which rule REALLY produced the level, because the structure
method must fall back when it can't work:

- no order block on the signal, or
- the block sits on the wrong side of the entry (a "stop" above a long's
  entry would fill instantly),

in which case it uses the ATR rule and tags the trade 'atr_fallback'.
Skipping those trades instead would bias the structure sample toward
OB-touching setups and corrupt the three-way comparison.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from quantscore import Signal


def _valid(stop: float, entry_price: float, direction: int) -> bool:
    """A stop must sit on the adverse side of the entry."""
    if math.isnan(stop):
        return False
    return stop < entry_price if direction == 1 else stop > entry_price


@dataclass(frozen=True)
class AtrStop:
    """entry -/+ k * ATR(200 at the signal bar)."""

    multiple: float = 2.0
    name: str = "atr"

    def stop_price(self, signal: Signal, entry_price: float,
                   atr: float) -> tuple[float, str]:
        direction = 1 if signal.direction == "long" else -1
        stop = entry_price - direction * self.multiple * atr
        if not _valid(stop, entry_price, direction):    # only possible if ATR is NaN
            return float("nan"), "invalid"
        return stop, self.name


@dataclass(frozen=True)
class FixedPctStop:
    """entry * (1 -/+ pct)."""

    pct: float = 0.025
    name: str = "fixed_pct"

    def stop_price(self, signal: Signal, entry_price: float,
                   atr: float) -> tuple[float, str]:
        direction = 1 if signal.direction == "long" else -1
        return entry_price * (1 - direction * self.pct), self.name


@dataclass(frozen=True)
class StructureStop:
    """Beyond the signal's nearest order block: below its bottom for a long,
    above its top for a short. Falls back to AtrStop when unusable."""

    fallback: AtrStop = AtrStop()
    name: str = "structure"

    def stop_price(self, signal: Signal, entry_price: float,
                   atr: float) -> tuple[float, str]:
        direction = 1 if signal.direction == "long" else -1
        ob = signal.nearest_order_block
        if ob is not None:
            stop = ob.btm if direction == 1 else ob.top
            if _valid(stop, entry_price, direction):
                return stop, self.name
        stop, tag = self.fallback.stop_price(signal, entry_price, atr)
        return stop, ("atr_fallback" if tag == self.fallback.name else tag)


def make_stop(method: str, cfg) -> AtrStop | FixedPctStop | StructureStop:
    """Build a stop method from a BacktestConfig-like object."""
    if method == "atr":
        return AtrStop(multiple=cfg.atr_multiple)
    if method == "fixed_pct":
        return FixedPctStop(pct=cfg.fixed_pct)
    if method == "structure":
        return StructureStop(fallback=AtrStop(multiple=cfg.atr_multiple))
    raise ValueError(f"unknown stop method {method!r}")
