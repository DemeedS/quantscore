"""All tunable parameters for the QuantScore module.

Defaults mirror the STEM Pine inputs exactly; the ScoreConfig section is new
(the 0-10 confidence layer) with the weights agreed in the port spec.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class EnvelopeConfig:
    """Nadaraya-Watson envelope, endpoint (non-repainting) version."""

    bandwidth: float = 8.0        # Pine input h1
    mult: float = 3.0             # Pine input mult1
    window: int = 500             # Pine hardcodes 500 weights (i = 0..499)
    mae_window: int = 499         # Pine: ta.sma(|src - out|, 499)


@dataclass(frozen=True)
class SMCConfig:
    """Smart Money Concepts context. Defaults = STEM inputs."""

    swing_length: int = 50        # Pine input 'length'
    internal_length: int = 5      # Pine hardcodes swings(5)
    atr_window: int = 200         # Pine: ta.atr(200)
    ob_filter: str = "atr"        # 'atr' | 'cumulative_mean_range'
    eq_len: int = 3               # EQH/EQL pivot confirmation bars
    eq_threshold: float = 0.1     # EQH/EQL sensitivity (x ATR)
    ifilter_confluence: bool = False  # Pine confluence filter (off by default)


@dataclass(frozen=True)
class ScoreConfig:
    """Additive confidence score. Positive weights add, penalties subtract.

    Direction conventions below are written for a LONG; shorts mirror them.
    """

    # -- factor weights ------------------------------------------------------
    trend_alignment: float = 2.0   # internal structure bullish or neutral
    location: float = 2.0          # price inside the discount zone
    order_block: float = 2.0       # price at/inside a bullish order block
    stretch_max: float = 2.0       # max points for depth beyond the band
    liquidity: float = 1.0         # recent EQL / swing low just below entry
    structure_shift: float = 1.0   # bullish internal CHoCH just formed
    counter_trend: float = -2.0    # swing structure strongly bearish
    vol_spike: float = -1.0        # ATR sharply elevated vs its own average

    # -- factor parameters ---------------------------------------------------
    zone_fraction: float = 1.0 / 3.0   # discount = bottom third of trailing range
    stretch_full_score_atr: float = 1.0  # full stretch points at >= 1 ATR(200) beyond band
    choch_lookback: int = 5            # bars within which a CHoCH counts as "just formed"
    liquidity_max_atr: float = 0.5     # level must sit within this many ATRs of entry
    liquidity_lookback: int = 100      # bars within which the level must have formed
    vol_atr_window: int = 14           # fast ATR for the spike penalty
    vol_avg_window: int = 100          # SMA window over the fast ATR
    vol_spike_ratio: float = 1.5       # spike when fast ATR > ratio * its SMA

    score_min: int = 0
    score_max: int = 10


@dataclass(frozen=True)
class QuantScoreConfig:
    envelope: EnvelopeConfig = field(default_factory=EnvelopeConfig)
    smc: SMCConfig = field(default_factory=SMCConfig)
    score: ScoreConfig = field(default_factory=ScoreConfig)
