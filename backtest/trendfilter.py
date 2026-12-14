"""Hard trend-alignment veto (Test C): three trend definitions, fixed lengths.

PRE-REGISTERED 2026-07-31, before any run (user-confirmed in session,
AskUserQuestion). These three definitions and their lengths were declared
ONCE; adding a fourth or adjusting a window after seeing results is exactly
the filter-searching this repo already proved manufactures fake edges:

- maslope: 50-day SMA of hourly closes (window 1200). Trend UP at bar t iff
  SMA[t] > SMA[t-24] (the SMA one day earlier), DOWN iff <.
- bos: the SMC swing structure state already snapshotted on every signal
  (Signal.trend_state.swing): UP iff 'bullish', DOWN iff 'bearish'.
- pricema: close vs the 200-day SMA of hourly closes (window 4800): UP iff
  close > SMA, DOWN iff close < SMA.

VETO RULE: keep longs only when trend is UP, shorts only when trend is DOWN.
Unknown trend — SMA warm-up NaN, exact ties, 'neutral' structure — is NEVER
aligned, so the signal is skipped (the data.macro.sma_regime convention:
unknown is never ON).

Everything is evaluated at the SIGNAL bar's close; the engine enters at the
next bar's open, so no value here uses information unavailable at entry.
The window/lag parameters exist for hand-checkable tests only — every run
uses the registered defaults.
"""

from __future__ import annotations

import pandas as pd

from quantscore import Signal

HOURS_PER_DAY = 24
MASLOPE_WINDOW = 50 * HOURS_PER_DAY    # 50-day SMA on hourly closes
MASLOPE_LAG = HOURS_PER_DAY            # slope measured vs one day earlier
PRICEMA_WINDOW = 200 * HOURS_PER_DAY   # the classic 200-day MA

_SWING_TREND = {"bullish": 1, "neutral": 0, "bearish": -1}


def trend_ma_slope(close: pd.Series, window: int = MASLOPE_WINDOW,
                   lag: int = MASLOPE_LAG) -> pd.Series:
    """Per-bar trend +1/0/-1: the window-bar SMA rising vs `lag` bars ago.
    NaN comparisons are False on both sides -> 0 (unknown)."""
    sma = close.rolling(window).mean()
    prev = sma.shift(lag)
    return (sma > prev).astype(int) - (sma < prev).astype(int)


def trend_price_ma(close: pd.Series,
                   window: int = PRICEMA_WINDOW) -> pd.Series:
    """Per-bar trend +1/0/-1: close above/below its own window-bar SMA."""
    sma = close.rolling(window).mean()
    return (close > sma).astype(int) - (close < sma).astype(int)


def _aligned(direction: str, trend: int) -> bool:
    return trend == (1 if direction == "long" else -1)


def veto_by_series(signals: list[Signal], trend: pd.Series) -> list[Signal]:
    """Keep signals whose direction matches the trend at their own bar."""
    return [s for s in signals
            if _aligned(s.direction, int(trend.loc[s.timestamp]))]


def veto_by_structure(signals: list[Signal]) -> list[Signal]:
    """Keep signals aligned with the SMC swing state they already carry."""
    return [s for s in signals
            if _aligned(s.direction, _SWING_TREND[s.trend_state.swing])]


def build_signal_sets(signals: list[Signal],
                      close: pd.Series) -> dict[str, list[Signal]]:
    """The three vetoed signal lists, keyed by registered variant id."""
    return {
        "maslope": veto_by_series(signals, trend_ma_slope(close)),
        "bos": veto_by_structure(signals),
        "pricema": veto_by_series(signals, trend_price_ma(close)),
    }
