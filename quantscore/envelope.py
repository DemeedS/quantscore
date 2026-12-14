"""Nadaraya-Watson envelope, ENDPOINT (non-repainting) version.

Port of Pine lines 366 (gauss) and 382-400 (endpoint method), plus the
crossing signals from lines 457-458. The endpoint estimator at bar t is a
one-sided gaussian-weighted mean of the last `window` closes:

    out[t] = sum_{i=0..window-1} close[t-i] * gauss(i, h) / sum(gauss(i, h))

Only bars <= t are used, so the value never changes once printed. Pine's
na-propagation is preserved: out is NaN until bar window-1, and mae (the band
half-width, an SMA of |close - out| over mae_window bars times mult) is NaN
until bar window + mae_window - 2 (~997 with defaults). No signals exist
before that warm-up completes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import EnvelopeConfig


def gauss(x, h: float):
    """Pine line 366: math.exp(-(x^2 / (h^2 * 2))). Accepts scalars or arrays."""
    x = np.asarray(x, dtype=float)
    out = np.exp(-(x**2) / (h * h * 2.0))
    return out if out.ndim else float(out)


@dataclass(frozen=True)
class EnvelopeResult:
    out: np.ndarray    # the endpoint estimate (Pine out1)
    mae: np.ndarray    # band half-width (Pine mae)
    upper: np.ndarray  # out + mae
    lower: np.ndarray  # out - mae


def compute_envelope(close: np.ndarray, cfg: EnvelopeConfig = EnvelopeConfig()) -> EnvelopeResult:
    close = np.asarray(close, dtype=float)
    n = len(close)
    window = cfg.window

    weights = gauss(np.arange(window), cfg.bandwidth)  # weights[0] = newest bar
    den = weights.sum()

    # np.convolve(close, weights)[t] == sum_i close[t-i] * weights[i] once the
    # kernel fully overlaps (t >= window-1), which is exactly the Pine loop.
    out = np.full(n, np.nan)
    if n >= window:
        conv = np.convolve(close, weights)
        out[window - 1:] = conv[window - 1: n] / den

    resid = np.abs(close - out)
    mae = (
        pd.Series(resid)
        .rolling(cfg.mae_window, min_periods=cfg.mae_window)
        .mean()
        .to_numpy()
        * cfg.mult
    )

    return EnvelopeResult(out=out, mae=mae, upper=out + mae, lower=out - mae)


def crossover(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pine ta.crossover: a > b on this bar AND a <= b on the previous bar.

    NaN on either bar makes the comparison False, matching Pine na semantics.
    First bar is always False (no previous bar).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    cross = np.zeros(len(a), dtype=bool)
    cross[1:] = (a[1:] > b[1:]) & (a[:-1] <= b[:-1])
    return cross


def crossunder(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pine ta.crossunder: a < b on this bar AND a >= b on the previous bar."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    cross = np.zeros(len(a), dtype=bool)
    cross[1:] = (a[1:] < b[1:]) & (a[:-1] >= b[:-1])
    return cross


def envelope_signals(close: np.ndarray, env: EnvelopeResult) -> np.ndarray:
    """Direction per bar: +1 long (close crossed under the lower band, Pine's
    up-triangle, line 457), -1 short (crossed over the upper band, line 458),
    0 otherwise."""
    direction = np.zeros(len(close), dtype=int)
    direction[crossunder(close, env.lower)] = 1
    direction[crossover(close, env.upper)] = -1
    return direction
