"""Smart Money Concepts context: swings, BOS/CHoCH, order blocks, EQH/EQL,
trailing extremes (premium/discount range).

Port of Pine lines 462-1044 (signal-relevant parts only). The engine processes
bars strictly in order, mutating state in the same sequence as Pine's
top-to-bottom per-bar execution, so `var` semantics (a series subscript [1]
reads the variable's value at the END of the previous bar) are reproduced by
capturing previous-bar values before any updates.

Documented deviations from the Pine source (see README):
- OB mitigation: the Pine loop mutates the array while iterating and resolves
  indices with array.indexof on the type value (first match wins), which is
  undefined behavior per Pine docs. We implement the clear intent: each order
  block is removed when close breaks its own bottom (bullish) / top (bearish).
- Degenerate OBs: when no bar in the structure interval passes the volatility
  filter, Pine pushes a garbage block (top=0, btm=99999999). We skip creating
  a block instead.
- Swing order blocks are always computed (Pine only records them when their
  display toggle is on; it is off by default).
- ta.pivothigh/pivotlow tie handling is implemented as strictly greater/less
  than both sides.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import SMCConfig


# ---------------------------------------------------------------------------
# Volatility measures (Pine lines 462-463)
# ---------------------------------------------------------------------------

def true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    """Pine ta.tr(true): first bar falls back to high - low."""
    tr = np.empty(len(high))
    tr[0] = high[0] - low[0]
    prev_close = close[:-1]
    tr[1:] = np.maximum.reduce([
        high[1:] - low[1:],
        np.abs(high[1:] - prev_close),
        np.abs(low[1:] - prev_close),
    ])
    return tr


def wilder_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, window: int) -> np.ndarray:
    """Pine ta.atr: RMA (Wilder smoothing, alpha=1/window) of true range,
    seeded with the SMA of the first `window` TRs, NaN before that."""
    tr = true_range(high, low, close)
    n = len(tr)
    atr = np.full(n, np.nan)
    if n < window:
        return atr
    atr[window - 1] = tr[:window].mean()
    for t in range(window, n):
        atr[t] = (atr[t - 1] * (window - 1) + tr[t]) / window
    return atr


def cumulative_mean_range(high: np.ndarray, low: np.ndarray) -> np.ndarray:
    """Pine line 463: ta.cum(high - low) / bar_index. Bar 0 divides by zero -> NaN."""
    cum = np.cumsum(high - low)
    idx = np.arange(len(high), dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = cum / idx
    out[0] = np.nan
    return out


# ---------------------------------------------------------------------------
# Data records
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OrderBlock:
    top: float
    btm: float
    bar: int          # bar whose high/low defines the block
    direction: int    # +1 bullish, -1 bearish
    kind: str         # 'internal' | 'swing'


@dataclass(frozen=True)
class LevelEvent:
    """A confirmed level (swing point or EQH/EQL). `bar` is the bar on which
    the level became known (confirmation), `pivot_bar` where it printed."""
    bar: int
    pivot_bar: int
    level: float


class SMCEngine:
    """Bar-by-bar SMC state machine. Call update(t) for t = 0..n-1 in order;
    read state between calls. All lookups at bar t use data with index <= t."""

    EVENT_NAMES = (
        "bull_ibos", "bull_ichoch", "bear_ibos", "bear_ichoch",
        "bull_bos", "bull_choch", "bear_bos", "bear_choch",
        "eqh", "eql",
    )

    def __init__(self, open_: np.ndarray, high: np.ndarray, low: np.ndarray,
                 close: np.ndarray, cfg: SMCConfig = SMCConfig()):
        self.open = np.asarray(open_, dtype=float)
        self.high = np.asarray(high, dtype=float)
        self.low = np.asarray(low, dtype=float)
        self.close = np.asarray(close, dtype=float)
        self.cfg = cfg
        self.n = len(self.close)

        self.atr = wilder_atr(self.high, self.low, self.close, cfg.atr_window)
        if cfg.ob_filter == "atr":
            self.ob_threshold = self.atr
        elif cfg.ob_filter == "cumulative_mean_range":
            self.ob_threshold = cumulative_mean_range(self.high, self.low)
        else:
            raise ValueError(f"unknown ob_filter: {cfg.ob_filter!r}")

        # ta.highest/ta.lowest windows for both swing detectors
        hs = pd.Series(self.high)
        ls = pd.Series(self.low)
        self._roll_max = {
            "swing": hs.rolling(cfg.swing_length).max().to_numpy(),
            "internal": hs.rolling(cfg.internal_length).max().to_numpy(),
        }
        self._roll_min = {
            "swing": ls.rolling(cfg.swing_length).min().to_numpy(),
            "internal": ls.rolling(cfg.internal_length).min().to_numpy(),
        }
        self._swing_len = {"swing": cfg.swing_length, "internal": cfg.internal_length}
        self._os = {"swing": 0, "internal": 0}

        # Pine global vars (lines 617-631)
        self.trend = 0
        self.itrend = 0
        self.top_y = 0.0
        self.top_x = 0
        self.btm_y = 0.0
        self.btm_x = 0
        self.itop_y = 0.0
        self.itop_x = 0
        self.ibtm_y = 0.0
        self.ibtm_x = 0
        self.trail_up = self.high[0] if self.n else np.nan
        self.trail_dn = self.low[0] if self.n else np.nan
        self.trail_up_x = 0
        self.trail_dn_x = 0
        self.top_cross = True
        self.btm_cross = True
        self.itop_cross = True
        self.ibtm_cross = True

        # EQH/EQL state (lines 988-992)
        self.eq_prev_top = 0.0
        self.eq_top_x = 0
        self.eq_prev_btm = 0.0
        self.eq_btm_x = 0

        # Active order blocks, newest first (Pine array.unshift order)
        self.internal_obs: list[OrderBlock] = []
        self.swing_obs: list[OrderBlock] = []

        # Histories for the scoring layer
        self.swing_top_events: list[LevelEvent] = []
        self.swing_btm_events: list[LevelEvent] = []
        self.eqh_events: list[LevelEvent] = []
        self.eql_events: list[LevelEvent] = []
        self.bull_ichoch_bars: list[int] = []
        self.bear_ichoch_bars: list[int] = []
        self.bull_choch_bars: list[int] = []
        self.bear_choch_bars: list[int] = []

        # Per-bar records
        self.trend_arr = np.zeros(self.n, dtype=int)
        self.itrend_arr = np.zeros(self.n, dtype=int)
        self.trail_up_arr = np.full(self.n, np.nan)
        self.trail_dn_arr = np.full(self.n, np.nan)
        self.events = {name: np.zeros(self.n, dtype=bool) for name in self.EVENT_NAMES}

        self._t = -1

    # -- helpers -------------------------------------------------------------

    def _swings(self, t: int, key: str) -> tuple[float, float]:
        """Pine swings() (lines 488-499): one-sided confirmation state machine.
        Returns (top, btm); 0.0 means no event, matching Pine."""
        length = self._swing_len[key]
        if t < length:
            return 0.0, 0.0
        upper = self._roll_max[key][t]   # highest high of bars t-length+1 .. t
        lower = self._roll_min[key][t]
        h_ref = self.high[t - length]
        l_ref = self.low[t - length]
        os_prev = self._os[key]
        if h_ref > upper:
            os_new = 0
        elif l_ref < lower:
            os_new = 1
        else:
            os_new = os_prev
        self._os[key] = os_new
        top = h_ref if (os_new == 0 and os_prev != 0) else 0.0
        btm = l_ref if (os_new == 1 and os_prev != 1) else 0.0
        return top, btm

    @staticmethod
    def _crossover(cur_a: float, prev_a: float, cur_b: float, prev_b: float) -> bool:
        if np.isnan(prev_a) or np.isnan(prev_b) or np.isnan(cur_a) or np.isnan(cur_b):
            return False
        return cur_a > cur_b and prev_a <= prev_b

    @staticmethod
    def _crossunder(cur_a: float, prev_a: float, cur_b: float, prev_b: float) -> bool:
        if np.isnan(prev_a) or np.isnan(prev_b) or np.isnan(cur_a) or np.isnan(cur_b):
            return False
        return cur_a < cur_b and prev_a >= prev_b

    def _ob_coord(self, t: int, use_max: bool, loc: int, kind: str) -> None:
        """Pine ob_coord() (lines 502-526): scan bars between the swing point
        (exclusive) and the current bar (exclusive), newest first, keeping the
        extreme low (bullish) / high (bearish) among bars whose range passes
        the volatility filter. Pine's tie rule (<= / >=) hands ties to the
        oldest bar because it scans newest-first."""
        found = False
        best_top = best_btm = 0.0
        best_idx = -1
        if use_max:  # bearish OB: highest filtered high
            mx = 0.0
            for i in range(1, t - loc):
                j = t - i
                th = self.ob_threshold[j]
                if not np.isnan(th) and (self.high[j] - self.low[j]) < th * 2:
                    if self.high[j] >= mx:
                        mx = self.high[j]
                        best_top, best_btm, best_idx = self.high[j], self.low[j], j
                        found = True
        else:  # bullish OB: lowest filtered low
            mn = 99999999.0
            for i in range(1, t - loc):
                j = t - i
                th = self.ob_threshold[j]
                if not np.isnan(th) and (self.high[j] - self.low[j]) < th * 2:
                    if self.low[j] <= mn:
                        mn = self.low[j]
                        best_top, best_btm, best_idx = self.high[j], self.low[j], j
                        found = True
        if not found:
            return  # deviation: Pine would push a degenerate block here
        ob = OrderBlock(top=float(best_top), btm=float(best_btm), bar=best_idx,
                        direction=-1 if use_max else 1, kind=kind)
        target = self.internal_obs if kind == "internal" else self.swing_obs
        target.insert(0, ob)

    def _mitigate(self, close: float, obs: list[OrderBlock]) -> list[OrderBlock]:
        """Pine lines 931-964 (intended semantics): a bullish OB dies when
        close < its bottom, a bearish OB when close > its top."""
        return [
            ob for ob in obs
            if not (ob.direction == 1 and close < ob.btm)
            and not (ob.direction == -1 and close > ob.top)
        ]

    def _pivot_high(self, t: int, length: int) -> float | None:
        """ta.pivothigh(length, length) as seen on bar t: pivot bar p = t - length,
        strictly greater than the `length` highs on each side."""
        p = t - length
        if p - length < 0:
            return None
        v = self.high[p]
        if (v > self.high[p - length:p]).all() and (v > self.high[p + 1:t + 1]).all():
            return v
        return None

    def _pivot_low(self, t: int, length: int) -> float | None:
        p = t - length
        if p - length < 0:
            return None
        v = self.low[p]
        if (v < self.low[p - length:p]).all() and (v < self.low[p + 1:t + 1]).all():
            return v
        return None

    # -- per-bar update --------------------------------------------------------

    def update(self, t: int) -> None:
        if t != self._t + 1:
            raise ValueError(f"bars must be processed in order (expected {self._t + 1}, got {t})")
        self._t = t
        cfg = self.cfg
        o, h, l, c = self.open[t], self.high[t], self.low[t], self.close[t]
        prev_close = self.close[t - 1] if t > 0 else np.nan

        # Series values of the level variables at the end of the previous bar,
        # needed because Pine's ta.crossover(close, top_y) reads top_y[1].
        prev_top_y, prev_btm_y = self.top_y, self.btm_y
        prev_itop_y, prev_ibtm_y = self.itop_y, self.ibtm_y

        top, btm = self._swings(t, "swing")
        itop, ibtm = self._swings(t, "internal")

        # Pivot high block (lines 703-736)
        if top:
            self.top_cross = True
            self.top_y = top
            self.top_x = t - cfg.swing_length
            self.trail_up = top
            self.trail_up_x = self.top_x
            self.swing_top_events.append(LevelEvent(t, self.top_x, top))
        if itop:
            self.itop_cross = True
            self.itop_y = itop
            self.itop_x = t - cfg.internal_length
        if h >= self.trail_up:
            self.trail_up = h
            self.trail_up_x = t

        # Pivot low block (lines 758-791)
        if btm:
            self.btm_cross = True
            self.btm_y = btm
            self.btm_x = t - cfg.swing_length
            self.trail_dn = btm
            self.trail_dn_x = self.btm_x
            self.swing_btm_events.append(LevelEvent(t, self.btm_x, btm))
        if ibtm:
            self.ibtm_cross = True
            self.ibtm_y = ibtm
            self.ibtm_x = t - cfg.internal_length
        if l <= self.trail_dn:
            self.trail_dn = l
            self.trail_dn_x = t

        # Confluence filters (lines 821-822, 874-875) -- ported as written,
        # including the asymmetric `open - low` term; off by default.
        bull_concordant = True
        bear_concordant = True
        if cfg.ifilter_confluence:
            bull_concordant = h - max(c, o) > min(c, o - l)
            bear_concordant = h - max(c, o) < min(c, o - l)

        # Internal bullish structure (line 825)
        if (self._crossover(c, prev_close, self.itop_y, prev_itop_y)
                and self.itop_cross and self.top_y != self.itop_y and bull_concordant):
            if self.itrend < 0:
                self.events["bull_ichoch"][t] = True
                self.bull_ichoch_bars.append(t)
            else:
                self.events["bull_ibos"][t] = True
            self.itop_cross = False
            self.itrend = 1
            self._ob_coord(t, use_max=False, loc=self.itop_x, kind="internal")

        # Swing bullish structure (line 848)
        if self._crossover(c, prev_close, self.top_y, prev_top_y) and self.top_cross:
            if self.trend < 0:
                self.events["bull_choch"][t] = True
                self.bull_choch_bars.append(t)
            else:
                self.events["bull_bos"][t] = True
            self._ob_coord(t, use_max=False, loc=self.top_x, kind="swing")
            self.top_cross = False
            self.trend = 1

        # Internal bearish structure (line 878)
        if (self._crossunder(c, prev_close, self.ibtm_y, prev_ibtm_y)
                and self.ibtm_cross and self.btm_y != self.ibtm_y and bear_concordant):
            if self.itrend > 0:
                self.events["bear_ichoch"][t] = True
                self.bear_ichoch_bars.append(t)
            else:
                self.events["bear_ibos"][t] = True
            self.ibtm_cross = False
            self.itrend = -1
            self._ob_coord(t, use_max=True, loc=self.ibtm_x, kind="internal")

        # Swing bearish structure (line 901)
        if self._crossunder(c, prev_close, self.btm_y, prev_btm_y) and self.btm_cross:
            if self.trend > 0:
                self.events["bear_choch"][t] = True
                self.bear_choch_bars.append(t)
            else:
                self.events["bear_bos"][t] = True
            self._ob_coord(t, use_max=True, loc=self.btm_x, kind="swing")
            self.btm_cross = False
            self.trend = -1

        # Order block mitigation (lines 931-964)
        self.internal_obs = self._mitigate(c, self.internal_obs)
        self.swing_obs = self._mitigate(c, self.swing_obs)

        # EQH/EQL (lines 994-1044)
        atr_t = self.atr[t]
        eq_top = self._pivot_high(t, cfg.eq_len)
        if eq_top is not None:
            mx = max(eq_top, self.eq_prev_top)
            mn = min(eq_top, self.eq_prev_top)
            if not np.isnan(atr_t) and mx < mn + atr_t * cfg.eq_threshold:
                self.events["eqh"][t] = True
                self.eqh_events.append(LevelEvent(t, t - cfg.eq_len, eq_top))
            self.eq_prev_top = eq_top
            self.eq_top_x = t - cfg.eq_len
        eq_btm = self._pivot_low(t, cfg.eq_len)
        if eq_btm is not None:
            mx = max(eq_btm, self.eq_prev_btm)
            mn = min(eq_btm, self.eq_prev_btm)
            if not np.isnan(atr_t) and mn > mx - atr_t * cfg.eq_threshold:
                self.events["eql"][t] = True
                self.eql_events.append(LevelEvent(t, t - cfg.eq_len, eq_btm))
            self.eq_prev_btm = eq_btm
            self.eq_btm_x = t - cfg.eq_len

        # Per-bar records
        self.trend_arr[t] = self.trend
        self.itrend_arr[t] = self.itrend
        self.trail_up_arr[t] = self.trail_up
        self.trail_dn_arr[t] = self.trail_dn


def compute_smc(df: pd.DataFrame, cfg: SMCConfig = SMCConfig()) -> tuple[pd.DataFrame, SMCEngine]:
    """Run the engine over a whole OHLC frame; returns (per-bar frame, engine).
    Column access is case-insensitive on open/high/low/close."""
    cols = {c.lower(): c for c in df.columns}
    o = df[cols["open"]].to_numpy(dtype=float)
    h = df[cols["high"]].to_numpy(dtype=float)
    l = df[cols["low"]].to_numpy(dtype=float)
    c = df[cols["close"]].to_numpy(dtype=float)
    engine = SMCEngine(o, h, l, c, cfg)
    for t in range(engine.n):
        engine.update(t)
    out = pd.DataFrame(
        {
            "trend": engine.trend_arr,
            "itrend": engine.itrend_arr,
            "trail_up": engine.trail_up_arr,
            "trail_dn": engine.trail_dn_arr,
            "atr": engine.atr,
            **{name: arr for name, arr in engine.events.items()},
        },
        index=df.index,
    )
    return out, engine
