"""Execution engine: (OHLCV frame, QuantScore signals) -> list[Trade].

Fill model (every rule here is pinned by tests/test_backtest_engine.py and
tests/test_backtest_exits.py):

- ENTRY: market at the OPEN of the bar AFTER the signal bar, slipped against
  us. A signal on the last bar can't be traded. Nothing later than the signal
  bar influenced the signal, so entries are structurally lookahead-free.
- TP: limit at the signal's opposite envelope band. Limit fills pay the fee
  but no slippage. If a bar OPENS beyond the TP, the resting limit fills at
  that better open price.
- STOP: market. If a bar opens beyond the stop (gap), the fill is the open —
  gaps are not protected. Otherwise the fill is the stop level, slipped.
- Both TP and stop touched within one bar: the stop is assumed to fill FIRST
  (worst case, agreed 2026-07-04); the trade is flagged `ambiguous_bar`.
- On the ENTRY bar only intrabar touches count (we entered at the open, so
  "gap at the open" has no meaning there).
- TIME STOP (optional, `time_stop_bars=N`): the position gets N bars of
  opportunity, the entry bar included. Intrabar stop/TP take precedence on
  the deadline bar (they happened before the close); if neither fired, the
  position closes at the deadline bar's CLOSE, market, slipped. Reason 'time'.
- BREAK-EVEN (optional, `breakeven=True`): once the bar's favorable extreme
  reaches entry + `breakeven_trigger_r` * initial risk, the stop moves to the
  entry price — EFFECTIVE FROM THE NEXT BAR (the same-bar trigger->dip order
  is unknowable from OHLC; deciding at bar close is the causal model). A hit
  on the moved stop is reason 'breakeven'; R-multiples keep the INITIAL risk
  denominator.
- R:R FILTER (optional, `min_rr`): reward/risk evaluated AT THE FILL —
  |opposite band - slipped entry| / |slipped entry - derived stop| (agreed
  2026-07-11: the true economics of the trade being taken; the open is known
  at execution time, so no lookahead). Signals below the threshold are
  skipped ('below_min_rr') BEFORE the in-position policy runs — an invalid
  setup never closes a live position under 'replace'. Every taken trade
  records its ratio in `Trade.rr`.
- One position at a time. A signal arriving while in a position is skipped
  ('ignore', default) or the position is closed at the same next-bar open the
  new trade enters at ('replace'). 'replace_opposite' replaces only when the
  new signal's direction differs; same-direction signals are skipped.
- Data ends with a position open: forced market close on the last bar's
  close, reason 'end_of_data'.
- TP MODE (2026-07-30, Test A): 'band' (default) = the signal's opposite
  envelope band; 'r_multiple' = entry +/- tp_r * initial risk, same limit
  semantics; 'none' = no profit target (tp_price/rr recorded as NaN).
- TRAILING STOP (optional, `trail_atr_mult=k`): at each bar CLOSE the stop
  ratchets to the bar's favorable extreme -/+ k * ATR(200 at the signal
  bar), never loosening — EFFECTIVE FROM THE NEXT BAR (same causal model as
  break-even). A hit on a trailed stop is reason 'trail'; R-multiples keep
  the INITIAL risk denominator, and Trade.stop_price stays the initial stop.

Everything is per-UNIT economics (returns, R-multiples) — position sizing
lives in metrics.portfolio_equity, keeping "does the signal work?" separate
from "how big were the bets?".
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantscore import Signal
from quantscore.smc import wilder_atr

from .config import BacktestConfig
from .stops import make_stop


@dataclass(frozen=True)
class Trade:
    signal_ts: object
    entry_ts: object
    exit_ts: object
    direction: str          # 'long' | 'short'
    confidence: int
    entry_price: float      # after slippage
    exit_price: float       # after slippage where applicable
    stop_price: float       # INITIAL stop (break-even moves don't rewrite it)
    tp_price: float
    exit_reason: str        # 'tp' | 'stop' | 'breakeven' | 'trail' | 'time' |
                            # 'end_of_data' | 'replaced'
    stop_source: str        # 'structure' | 'atr' | 'atr_fallback' | 'fixed_pct'
    ambiguous_bar: bool     # worst-case rule applied on the exit bar
    bars_held: int
    gross_return: float     # signed fraction of entry notional, before costs
    net_return: float       # after both fees and all slippage
    r_multiple: float       # net pnl per unit / initial risk per unit
    be_armed: bool = False  # break-even trigger was reached during the trade
    rr: float = float("nan")  # reward/risk at entry: |tp - fill| / |fill - stop|

    @property
    def net_pnl_per_unit(self) -> float:
        return self.net_return * self.entry_price


@dataclass(frozen=True)
class SkippedSignal:
    timestamp: object
    direction: str
    confidence: int
    reason: str             # 'in_position' | 'below_min_confidence' |
                            # 'below_min_rr' | 'last_bar' | 'no_stop'


@dataclass(frozen=True)
class BacktestResult:
    trades: list[Trade]
    skipped: list[SkippedSignal]
    stop_method: str


def _exit_on_bar(direction: int, o: float, h: float, l: float,
                 stop: float, tp: float, slip: float,
                 entry_bar: bool) -> tuple[float, str, bool] | None:
    """Exit fill on this bar, or None. Returns (price, reason, ambiguous)."""
    if not entry_bar:                      # gap checks only make sense at an open
        if (o <= stop) if direction == 1 else (o >= stop):
            return o * (1 - direction * slip), "stop", False
        if (o >= tp) if direction == 1 else (o <= tp):
            return o, "tp", False          # limit fills at the better open
    hit_stop = (l <= stop) if direction == 1 else (h >= stop)
    hit_tp = (h >= tp) if direction == 1 else (l <= tp)
    if hit_stop:                           # stop wins ties: worst case
        return stop * (1 - direction * slip), "stop", hit_tp
    if hit_tp:
        return tp, "tp", False
    return None


def _make_trade(sig: Signal, entry_idx: int, exit_idx: int, entry: float,
                exit_: float, stop: float, tp: float, reason: str, source: str,
                ambiguous: bool, ts: pd.Index, cfg: BacktestConfig,
                be_armed: bool) -> Trade:
    direction = 1 if sig.direction == "long" else -1
    gross = direction * (exit_ - entry)                       # per unit
    fees = cfg.fee_rate * (entry + exit_)
    net = gross - fees
    risk = abs(entry - stop)
    return Trade(
        signal_ts=sig.timestamp, entry_ts=ts[entry_idx], exit_ts=ts[exit_idx],
        direction=sig.direction, confidence=sig.confidence_0_10,
        entry_price=entry, exit_price=exit_, stop_price=stop,
        tp_price=tp if math.isfinite(tp) else float("nan"),
        exit_reason=reason, stop_source=source, ambiguous_bar=ambiguous,
        bars_held=exit_idx - entry_idx,
        gross_return=gross / entry, net_return=net / entry,
        r_multiple=net / risk if risk > 0 else float("nan"),
        be_armed=be_armed,
        rr=(abs(tp - entry) / risk if risk > 0 and math.isfinite(tp)
            else float("nan")),
    )


def simulate(df: pd.DataFrame, signals: list[Signal],
             cfg: BacktestConfig = BacktestConfig()) -> BacktestResult:
    o = df["open"].to_numpy(float)
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)
    ts = df.index
    n = len(df)
    atr = wilder_atr(h, l, c, 200)
    stop_method = make_stop(cfg.stop_method, cfg)
    slip = cfg.slippage_rate

    trades: list[Trade] = []
    skipped: list[SkippedSignal] = []
    open_pos: dict | None = None           # state of the currently open trade

    def close_open(exit_idx: int, exit_price: float, reason: str,
                   ambiguous: bool = False) -> None:
        nonlocal open_pos
        p = open_pos
        trades.append(_make_trade(
            p["sig"], p["entry_idx"], exit_idx, p["entry"], exit_price,
            p["stop_init"], p["tp"], reason, p["source"], ambiguous, ts, cfg,
            p["be_moved"]))
        open_pos = None

    def advance(j: int) -> bool:
        """Process bar j for the open position. Order inside the bar:
        (1) stop/TP (gap at open, then intrabar) with the CURRENT stop;
        (2) time-stop deadline at the close;
        (3) break-even trigger / trailing ratchet — move the stop for the
            NEXT bar.
        Returns True if the position closed on this bar."""
        p = open_pos
        hit = _exit_on_bar(p["dir"], o[j], h[j], l[j], p["stop"], p["tp"],
                           slip, entry_bar=(j == p["entry_idx"]))
        if hit:
            price, reason, ambiguous = hit
            if reason == "stop":
                if p["trailed"]:
                    reason = "trail"
                elif p["be_moved"]:
                    reason = "breakeven"
            close_open(j, price, reason, ambiguous)
            return True
        if (cfg.time_stop_bars is not None
                and j >= p["entry_idx"] + cfg.time_stop_bars - 1):
            close_open(j, c[j] * (1 - p["dir"] * slip), "time")
            return True
        if cfg.breakeven and not p["be_moved"]:
            trigger = p["entry"] + p["dir"] * cfg.breakeven_trigger_r * p["risk"]
            if (h[j] >= trigger) if p["dir"] == 1 else (l[j] <= trigger):
                p["stop"] = p["entry"]      # effective from the next bar
                p["be_moved"] = True
        if cfg.trail_atr_mult is not None and not np.isnan(p["atr_sig"]):
            cand = (h[j] - cfg.trail_atr_mult * p["atr_sig"] if p["dir"] == 1
                    else l[j] + cfg.trail_atr_mult * p["atr_sig"])
            if (cand > p["stop"]) if p["dir"] == 1 else (cand < p["stop"]):
                p["stop"] = cand            # ratchet, effective next bar
                p["trailed"] = True
        return False

    for sig in signals:
        if sig.confidence_0_10 < cfg.min_confidence:
            skipped.append(SkippedSignal(sig.timestamp, sig.direction,
                                         sig.confidence_0_10,
                                         "below_min_confidence"))
            continue
        sig_idx = ts.get_loc(sig.timestamp)
        entry_idx = sig_idx + 1
        if entry_idx >= n:
            skipped.append(SkippedSignal(sig.timestamp, sig.direction,
                                         sig.confidence_0_10, "last_bar"))
            continue

        # -- advance the open position through the bar BEFORE this entry bar:
        # if it exits by the signal bar's close we are flat at the next open --
        if open_pos is not None:
            for j in range(open_pos["cursor"], entry_idx):
                if advance(j):
                    break
            else:
                open_pos["cursor"] = entry_idx

        # -- validate the setup FIRST (stop + R:R): an invalid setup must not
        # affect the open position, so these checks precede the policy below --
        direction = 1 if sig.direction == "long" else -1
        entry = o[entry_idx] * (1 + direction * slip)
        stop, source = stop_method.stop_price(sig, entry, atr[sig_idx])
        if source == "invalid" or np.isnan(stop):
            skipped.append(SkippedSignal(sig.timestamp, sig.direction,
                                         sig.confidence_0_10, "no_stop"))
            continue
        if cfg.tp_mode == "band":
            tp = sig.envelope_upper if direction == 1 else sig.envelope_lower
        elif cfg.tp_mode == "r_multiple":
            tp = entry + direction * cfg.tp_r * abs(entry - stop)
        else:                               # 'none': no profit target
            tp = direction * math.inf
        if (cfg.min_rr is not None
                and abs(tp - entry) / abs(entry - stop) < cfg.min_rr):
            skipped.append(SkippedSignal(sig.timestamp, sig.direction,
                                         sig.confidence_0_10, "below_min_rr"))
            continue

        if open_pos is not None:            # still open when the new trade would enter
            if (cfg.on_signal_while_open == "ignore"
                    or (cfg.on_signal_while_open == "replace_opposite"
                        and direction == open_pos["dir"])):
                skipped.append(SkippedSignal(sig.timestamp, sig.direction,
                                             sig.confidence_0_10, "in_position"))
                continue
            # 'replace': market-close at the same open the new trade enters at
            exit_price = o[entry_idx] * (1 - open_pos["dir"] * slip)
            close_open(entry_idx, exit_price, "replaced")

        # -- enter -------------------------------------------------------------
        open_pos = {"sig": sig, "dir": direction, "entry_idx": entry_idx,
                    "entry": entry, "stop": stop, "stop_init": stop,
                    "risk": abs(entry - stop), "be_moved": False,
                    "trailed": False, "atr_sig": atr[sig_idx],
                    "tp": tp, "source": source, "cursor": entry_idx}

    # -- run the last open position to the end of the data -----------------
    if open_pos is not None:
        for j in range(open_pos["cursor"], n):
            if advance(j):
                break
        else:
            exit_price = c[n - 1] * (1 - open_pos["dir"] * slip)
            close_open(n - 1, exit_price, "end_of_data")

    return BacktestResult(trades=trades, skipped=skipped,
                          stop_method=cfg.stop_method)
