"""QuantScore: Python port of the STEM TradingView indicator (signal logic only).

Sub-agent #1 of the BTC trading bot. Fuses a non-repainting Nadaraya-Watson
envelope (entry trigger) with Smart Money Concepts context (trend structure,
order blocks, EQH/EQL, premium/discount zones) and emits scored signals.
"""

from .calculator import amount_of_fixation, entry_volume_into_transaction
from .config import EnvelopeConfig, QuantScoreConfig, ScoreConfig, SMCConfig
from .scoring import FactorHit, ScoreInputs, ScoreResult, score_signal
from .signals import QuantScoreResult, Signal, TrendState, analyze, latest_signal
from .smc import LevelEvent, OrderBlock, SMCEngine

__all__ = [
    "amount_of_fixation",
    "entry_volume_into_transaction",
    "EnvelopeConfig",
    "QuantScoreConfig",
    "ScoreConfig",
    "SMCConfig",
    "FactorHit",
    "ScoreInputs",
    "ScoreResult",
    "score_signal",
    "QuantScoreResult",
    "Signal",
    "TrendState",
    "analyze",
    "latest_signal",
    "LevelEvent",
    "OrderBlock",
    "SMCEngine",
]
