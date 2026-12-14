"""Factor-by-factor tests for the confidence score.

Strategy: a baseline ScoreInputs where NO factor fires (confidence 0), then
toggle exactly one factor per test and assert only it fired, with the expected
points. All expected numbers are trivial hand arithmetic.
"""

from dataclasses import replace

import pytest

from quantscore.config import ScoreConfig
from quantscore.scoring import ScoreInputs, score_signal
from quantscore.smc import LevelEvent, OrderBlock

CFG = ScoreConfig()

# Long baseline: internal trend opposing (no alignment), close mid-range (no
# location), no OBs/levels/CHoCH, band_lower below close (no stretch),
# swing trend neutral (no penalty), calm fast ATR (no spike).
BASE = ScoreInputs(
    direction=1,
    bar=100,
    close=100.0,
    band_lower=99.0,
    band_upper=120.0,
    atr=2.0,
    atr_fast=1.0,
    atr_fast_avg=1.0,
    trend=0,
    itrend=-1,
    trail_up=110.0,
    trail_dn=90.0,
)


def fired(result):
    return {f.name: f.points for f in result.factors}


class TestBaseline:
    def test_nothing_fires(self):
        r = score_signal(BASE, CFG)
        assert r.confidence == 0 and r.factors == ()


class TestPositiveFactors:
    def test_trend_alignment_neutral_counts(self):
        r = score_signal(replace(BASE, itrend=0), CFG)
        assert fired(r) == {"trend_alignment": 2.0} and r.confidence == 2

    def test_trend_alignment_bullish_counts(self):
        r = score_signal(replace(BASE, itrend=1), CFG)
        assert fired(r) == {"trend_alignment": 2.0}

    def test_location_discount_zone(self):
        # range [90, 110], boundary = 90 + 20/3 = 96.67; close 95 qualifies.
        # band_lower dropped to 80 so stretch stays out of the picture.
        r = score_signal(replace(BASE, close=95.0, band_lower=80.0), CFG)
        assert fired(r) == {"location": 2.0}

    def test_location_boundary_excluded_above(self):
        r = score_signal(replace(BASE, close=97.0, band_lower=80.0), CFG)
        assert fired(r) == {}

    def test_order_block_inside(self):
        ob = OrderBlock(top=101.0, btm=99.5, bar=42, direction=1, kind="internal")
        r = score_signal(replace(BASE, order_blocks=(ob,)), CFG)
        assert fired(r) == {"order_block": 2.0}

    def test_order_block_wrong_direction_ignored(self):
        ob = OrderBlock(top=101.0, btm=99.5, bar=42, direction=-1, kind="internal")
        r = score_signal(replace(BASE, order_blocks=(ob,)), CFG)
        assert fired(r) == {}

    def test_stretch_full_points_at_one_atr(self):
        # depth = 104 - 100 = 4 = 2 ATR -> capped at full 2.0
        r = score_signal(replace(BASE, band_lower=104.0), CFG)
        assert fired(r) == {"stretch": 2.0}

    def test_stretch_scales_linearly(self):
        # depth = 1 = 0.5 ATR -> 2.0 * 0.5 = 1.0 point
        r = score_signal(replace(BASE, band_lower=101.0), CFG)
        assert fired(r) == {"stretch": 1.0} and r.confidence == 1

    def test_liquidity_level_just_below(self):
        # gap 0.5 <= 0.5 * ATR(2) = 1.0 and within lookback
        ev = LevelEvent(bar=95, pivot_bar=92, level=99.5)
        r = score_signal(replace(BASE, liquidity_levels=(ev,)), CFG)
        assert fired(r) == {"liquidity": 1.0}

    def test_liquidity_too_far_or_above_or_stale(self):
        too_far = LevelEvent(bar=95, pivot_bar=92, level=98.0)   # gap 2 > 1
        above = LevelEvent(bar=95, pivot_bar=92, level=101.0)    # resistance, not support
        stale = LevelEvent(bar=BASE.bar - CFG.liquidity_lookback - 1, pivot_bar=0, level=99.5)
        for ev in (too_far, above, stale):
            assert fired(score_signal(replace(BASE, liquidity_levels=(ev,)), CFG)) == {}

    def test_structure_shift_recent_choch(self):
        r = score_signal(replace(BASE, recent_choch_bars=(97,)), CFG)
        assert fired(r) == {"structure_shift": 1.0}

    def test_structure_shift_stale_choch(self):
        r = score_signal(replace(BASE, recent_choch_bars=(90,)), CFG)  # 10 > lookback 5
        assert fired(r) == {}


class TestPenalties:
    def test_counter_trend_clamps_at_zero(self):
        r = score_signal(replace(BASE, trend=-1), CFG)
        assert fired(r) == {"counter_trend": -2.0} and r.confidence == 0

    def test_counter_trend_offsets_alignment(self):
        r = score_signal(replace(BASE, itrend=0, trend=-1), CFG)
        assert fired(r) == {"trend_alignment": 2.0, "counter_trend": -2.0}
        assert r.confidence == 0

    def test_vol_spike(self):
        r = score_signal(replace(BASE, itrend=0, atr_fast=2.0, atr_fast_avg=1.0), CFG)
        assert fired(r) == {"trend_alignment": 2.0, "vol_spike": -1.0}
        assert r.confidence == 1


class TestAggregation:
    def test_max_score_is_ten(self):
        ob = OrderBlock(top=96.0, btm=94.0, bar=42, direction=1, kind="swing")
        ev = LevelEvent(bar=95, pivot_bar=92, level=94.5)
        inp = replace(
            BASE, itrend=1, close=95.0, band_lower=99.0,  # depth 4 = 2 ATR -> full
            order_blocks=(ob,), liquidity_levels=(ev,), recent_choch_bars=(98,),
        )
        r = score_signal(inp, CFG)
        # 2 (trend) + 2 (location) + 2 (ob) + 2 (stretch) + 1 (liq) + 1 (choch) = 10
        assert r.confidence == 10 and len(r.factors) == 6

    def test_rounding_half_up(self):
        # trend 2.0 + stretch 0.5 (depth 0.5 = 0.25 ATR) = 2.5 -> rounds to 3
        r = score_signal(replace(BASE, itrend=0, band_lower=100.5), CFG)
        assert sum(f.points for f in r.factors) == pytest.approx(2.5)
        assert r.confidence == 3

    def test_short_mirror(self):
        # Short: internal trend bearish aligns, close in premium (>= 103.33),
        # depth above upper band, bearish OB, EQH above, bearish CHoCH recent.
        ob = OrderBlock(top=106.0, btm=104.0, bar=42, direction=-1, kind="internal")
        ev = LevelEvent(bar=95, pivot_bar=92, level=105.5)
        inp = ScoreInputs(
            direction=-1, bar=100, close=105.0,
            band_lower=80.0, band_upper=101.0,   # depth 4 = 2 ATR -> full stretch
            atr=2.0, atr_fast=1.0, atr_fast_avg=1.0,
            trend=0, itrend=-1, trail_up=110.0, trail_dn=90.0,
            order_blocks=(ob,), liquidity_levels=(ev,), recent_choch_bars=(98,),
        )
        r = score_signal(inp, CFG)
        assert r.confidence == 10

    def test_short_counter_trend_penalty(self):
        inp = ScoreInputs(
            direction=-1, bar=100, close=100.0,
            band_lower=80.0, band_upper=101.0,
            atr=2.0, atr_fast=1.0, atr_fast_avg=1.0,
            trend=1, itrend=1, trail_up=110.0, trail_dn=90.0,
        )
        r = score_signal(inp, CFG)
        assert fired(r) == {"counter_trend": -2.0}

    def test_invalid_direction_rejected(self):
        with pytest.raises(ValueError):
            score_signal(replace(BASE, direction=0), CFG)
