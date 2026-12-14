"""Hand-traced oracle tests for the SMC engine.

The 13-bar scenario below was traced by hand through the Pine logic
(swings -> BOS/CHoCH -> order blocks -> mitigation) before the module was
written; every expected value in the assertions comes from that paper trace,
not from running the code.
"""

import numpy as np
import pandas as pd
import pytest

from quantscore.config import SMCConfig
from quantscore.smc import (
    SMCEngine,
    compute_smc,
    cumulative_mean_range,
    true_range,
    wilder_atr,
)


class TestVolatility:
    # h=[10,12,11,13,14], l=[9,10,9.5,11,12.5], c=[9.5,11,10,12.5,13]
    # TR = [1, 2.5, 1.5, 3, 1.5] (hand-computed, first bar = high-low)
    H = np.array([10.0, 12.0, 11.0, 13.0, 14.0])
    L = np.array([9.0, 10.0, 9.5, 11.0, 12.5])
    C = np.array([9.5, 11.0, 10.0, 12.5, 13.0])

    def test_true_range(self):
        np.testing.assert_allclose(true_range(self.H, self.L, self.C),
                                   [1.0, 2.5, 1.5, 3.0, 1.5])

    def test_wilder_atr_window3(self):
        # seed: (1 + 2.5 + 1.5)/3 = 5/3
        # atr[3] = (5/3 * 2 + 3)/3 = 19/9
        # atr[4] = (19/9 * 2 + 1.5)/3 = 51.5/27
        atr = wilder_atr(self.H, self.L, self.C, 3)
        assert np.isnan(atr[:2]).all()
        assert atr[2] == pytest.approx(5 / 3, rel=1e-12)
        assert atr[3] == pytest.approx(19 / 9, rel=1e-12)
        assert atr[4] == pytest.approx(51.5 / 27, rel=1e-12)

    def test_cumulative_mean_range(self):
        # ranges [1, 2, 1.5]: cum [1, 3, 4.5]; / bar_index -> [na, 3, 2.25]
        cmr = cumulative_mean_range(np.array([11.0, 12, 11.5]), np.array([10.0, 10, 10]))
        assert np.isnan(cmr[0])
        np.testing.assert_allclose(cmr[1:], [3.0, 2.25])


# ---------------------------------------------------------------------------
# 13-bar hand trace. swing_length=3, internal_length=2, cumulative-mean-range
# OB filter (valid from bar 1, unlike ATR(200)). Expected timeline:
#   t=4  swing bottom confirmed (btm=9.0 printed at bar 1)
#   t=8  swing top confirmed (top=12.0 printed at bar 5)
#   t=10 bullish swing BOS (close 12.5 crosses over 12.0), trend 0->+1;
#        swing bullish OB = bar 8 (top=10.4, btm=9.8: lowest filtered low in 6..9).
#        Internal break is BLOCKED by the top_y != itop_y guard (both 12.0).
#   t=11 bearish internal BOS (close 9.5 crosses under internal bottom 9.8),
#        itrend 0->-1; internal bearish OB = bar 10 (top=12.6, btm=11.9).
#        The bullish swing OB is mitigated same bar (9.5 < 9.8).
#   t=12 bearish swing CHoCH (close 8.5 crosses under 9.0, trend was +1),
#        trend -> -1; swing bearish OB = bar 10 (bar 11 fails the volatility
#        filter: range 3.7 >= 2 * cmean 1.2636).
# ---------------------------------------------------------------------------
HIGH = np.array([10.5, 10.2, 10.8, 10.9, 11.0, 12.0, 11.0, 10.5, 10.4, 10.6, 12.6, 12.7, 9.8])
LOW = np.array([10.0, 9.0, 9.5, 9.6, 9.7, 10.8, 10.2, 9.9, 9.8, 9.9, 11.9, 9.0, 8.3])
CLOSE = np.array([10.2, 10.0, 10.0, 10.0, 10.0, 11.0, 10.5, 10.2, 10.0, 10.3, 12.5, 9.5, 8.5])
CFG = SMCConfig(swing_length=3, internal_length=2, ob_filter="cumulative_mean_range")


@pytest.fixture(scope="module")
def engine():
    eng = SMCEngine(CLOSE.copy(), HIGH, LOW, CLOSE, CFG)  # open == close (filter off)
    for t in range(eng.n):
        eng.update(t)
    return eng


class TestSwingsAndStructure:
    def test_swing_events_and_levels(self, engine):
        assert [(e.bar, e.pivot_bar, e.level) for e in engine.swing_btm_events] == [(4, 1, 9.0)]
        assert [(e.bar, e.pivot_bar, e.level) for e in engine.swing_top_events] == [(8, 5, 12.0)]

    def test_bull_bos_at_t10(self, engine):
        assert engine.events["bull_bos"][10]
        assert not engine.events["bull_choch"].any()
        # internal break suppressed by the top_y != itop_y guard (both 12.0)
        assert not engine.events["bull_ibos"][10] and not engine.events["bull_ichoch"][10]

    def test_bear_internal_bos_at_t11(self, engine):
        assert engine.events["bear_ibos"][11]

    def test_bear_swing_choch_at_t12(self, engine):
        assert engine.events["bear_choch"][12]
        assert not engine.events["bear_bos"].any()
        assert engine.bear_choch_bars == [12]

    def test_final_trend_state(self, engine):
        assert engine.trend == -1 and engine.itrend == -1
        # trend history: 0 until t=9, +1 for t=10..11, -1 at t=12
        np.testing.assert_array_equal(engine.trend_arr[:10], np.zeros(10, dtype=int))
        assert list(engine.trend_arr[10:]) == [1, 1, -1]
        assert list(engine.itrend_arr[10:]) == [0, -1, -1]


class TestOrderBlocks:
    def test_swing_bearish_ob_levels(self, engine):
        assert len(engine.swing_obs) == 1
        ob = engine.swing_obs[0]
        assert (ob.top, ob.btm, ob.bar, ob.direction, ob.kind) == (12.6, 11.9, 10, -1, "swing")

    def test_bullish_ob_was_created_then_mitigated(self, engine):
        # created at t=10 (top=10.4, btm=9.8, bar 8), killed at t=11 by close 9.5 < 9.8
        assert all(ob.direction == -1 for ob in engine.swing_obs)

    def test_internal_bearish_ob(self, engine):
        assert len(engine.internal_obs) == 1
        ob = engine.internal_obs[0]
        assert (ob.top, ob.btm, ob.bar, ob.direction, ob.kind) == (12.6, 11.9, 10, -1, "internal")


class TestTrailingExtremes:
    def test_trail_arrays_hand_traced(self, engine):
        np.testing.assert_allclose(
            engine.trail_up_arr,
            [10.5, 10.5, 10.8, 10.9, 11.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.6, 12.7, 12.7],
        )
        np.testing.assert_allclose(
            engine.trail_dn_arr,
            [10.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 8.3],
        )


class TestEqualHighsLows:
    def test_eqh_hand_computed(self):
        # Two pivot highs 11 and 11.02; ATR(2) at t=4 is 2.01125 (hand-computed),
        # threshold 0.5 -> |11.02 - 11| within 1.0056 -> EQH fires at t=4.
        h = np.array([10.0, 11.0, 10.0, 11.02, 10.0])
        l = np.array([8.0, 8.1, 8.2, 8.3, 8.4])   # rising lows: no low pivots
        c = np.array([9.0, 9.5, 9.0, 9.6, 9.0])
        cfg = SMCConfig(eq_len=1, eq_threshold=0.5, atr_window=2)
        eng = SMCEngine(c, h, l, c, cfg)
        for t in range(eng.n):
            eng.update(t)
        assert eng.atr[4] == pytest.approx(2.01125, rel=1e-12)
        assert eng.events["eqh"][4] and eng.events["eqh"].sum() == 1
        assert [(e.bar, e.pivot_bar, e.level) for e in eng.eqh_events] == [(4, 3, 11.02)]
        assert not eng.events["eql"].any()

    def test_eql_hand_computed(self):
        # Mirror case: pivot lows 9 and 9.01, ATR(2) at t=4 = 2.00375.
        h = np.array([12.0, 11.9, 11.8, 11.7, 11.6])  # falling highs: no high pivots
        l = np.array([10.0, 9.0, 10.0, 9.01, 10.0])
        c = np.array([11.0, 10.0, 11.0, 10.0, 11.0])
        cfg = SMCConfig(eq_len=1, eq_threshold=0.5, atr_window=2)
        eng = SMCEngine(c, h, l, c, cfg)
        for t in range(eng.n):
            eng.update(t)
        assert eng.events["eql"][4] and eng.events["eql"].sum() == 1
        assert not eng.events["eqh"].any()


class TestComputeSmcWrapper:
    def test_dataframe_roundtrip(self):
        df = pd.DataFrame({"Open": CLOSE, "High": HIGH, "Low": LOW, "Close": CLOSE})
        frame, eng = compute_smc(df, CFG)
        assert frame["bull_bos"][10] and frame["bear_choch"][12]
        assert list(frame["trend"][10:]) == [1, 1, -1]

    def test_out_of_order_update_rejected(self):
        eng = SMCEngine(CLOSE, HIGH, LOW, CLOSE, CFG)
        eng.update(0)
        with pytest.raises(ValueError):
            eng.update(2)
