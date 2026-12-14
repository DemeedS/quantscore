"""All backtester tunables.

Defaults encode the decisions agreed 2026-07-04:
- costs deliberately padded (0.10% fee + 0.05% slippage per side, worse than
  Bybit's 0.055% taker) — an edge that only survives optimistic costs is not
  an edge;
- a signal arriving while a position is open is IGNORED (logged as skipped);
- when one bar touches both TP and stop, the stop is assumed to fill first
  (worst case; the trade is flagged `ambiguous_bar`).
"""

from __future__ import annotations

from dataclasses import dataclass

STOP_METHODS = ("structure", "atr", "fixed_pct")


@dataclass(frozen=True)
class BacktestConfig:
    # -- costs (fraction of notional, per side) ------------------------------
    fee_rate: float = 0.001         # 0.10% taker fee, both entry and exit
    slippage_rate: float = 0.0005   # 0.05% on MARKET fills (entry, stop, eod);
                                    # limit TP fills get none

    # -- stop-loss -----------------------------------------------------------
    stop_method: str = "atr"        # 'structure' | 'atr' | 'fixed_pct'
    atr_multiple: float = 2.0       # 'atr': entry -/+ k * ATR(200)
    fixed_pct: float = 0.025        # 'fixed_pct': 2.5% adverse move

    # -- policy ---------------------------------------------------------------
    on_signal_while_open: str = "ignore"   # 'ignore' | 'replace'
    min_confidence: int = 0                # filter: skip signals scoring below

    # -- exit experiments (all OFF by default; see run_exits.py) ---------------
    time_stop_bars: int | None = None   # close at market if TP not hit within N bars
    breakeven: bool = False             # move stop to entry after +trigger R in favor
    breakeven_trigger_r: float = 1.0    # trigger, in initial-risk (R) units

    # -- entry filter (Roman's rule, 2026-07-11: only trade R:R >= 2) ----------
    min_rr: float | None = None         # skip signals whose reward/risk < this;
                                        # evaluated at the FILL (slipped entry,
                                        # derived stop, opposite band as reward)

    # -- trend-following exits (2026-07-30, Test A; all OFF by default) --------
    tp_mode: str = "band"           # 'band' | 'r_multiple' | 'none'
    tp_r: float = 2.0               # 'r_multiple': TP at entry +/- tp_r * risk
    trail_atr_mult: float | None = None  # trailing stop: favorable extreme -/+
                                         # k * ATR(200 at the signal bar),
                                         # ratchet only, effective NEXT bar

    # -- portfolio sizing ------------------------------------------------------
    initial_equity: float = 10_000.0
    risk_per_trade: float = 0.01    # flat fraction of equity risked per trade
    sizing_bands: tuple[tuple[int, float], ...] | None = None
    # e.g. ((8, 0.02), (6, 0.01), (0, 0.0)): first band whose threshold <=
    # confidence applies, scanned highest first; 0.0 = don't take the trade.
    # None = flat `risk_per_trade` for every confidence.

    def __post_init__(self):
        if self.stop_method not in STOP_METHODS:
            raise ValueError(f"stop_method must be one of {STOP_METHODS}")
        if self.on_signal_while_open not in ("ignore", "replace",
                                             "replace_opposite"):
            raise ValueError("on_signal_while_open must be 'ignore', "
                             "'replace', or 'replace_opposite'")
        if self.tp_mode not in ("band", "r_multiple", "none"):
            raise ValueError("tp_mode must be 'band', 'r_multiple', or 'none'")
        if self.tp_r <= 0:
            raise ValueError("tp_r must be positive")
        if self.trail_atr_mult is not None and self.trail_atr_mult <= 0:
            raise ValueError("trail_atr_mult must be positive, or None")
        if self.min_rr is not None and self.tp_mode == "none":
            raise ValueError("min_rr needs a take-profit (tp_mode != 'none')")
        if self.time_stop_bars is not None and self.time_stop_bars < 1:
            raise ValueError("time_stop_bars must be >= 1, or None to disable")
        if self.breakeven_trigger_r <= 0:
            raise ValueError("breakeven_trigger_r must be positive")
        if self.min_rr is not None and self.min_rr <= 0:
            raise ValueError("min_rr must be positive, or None to disable")

    def risk_for(self, confidence: int) -> float:
        """Risk fraction of equity for a trade at this confidence."""
        if self.sizing_bands is None:
            return self.risk_per_trade
        for threshold, fraction in sorted(self.sizing_bands, reverse=True):
            if confidence >= threshold:
                return fraction
        return 0.0
