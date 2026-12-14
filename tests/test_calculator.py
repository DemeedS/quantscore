"""Hand-computed oracle tests for the calculator.

Every expected value below was worked out by hand from the LIVE STEM formulas
(confirmed against Roman's on-chart table, 2026-07-06), NOT by running the
module. The exact screenshot values live in tests/test_golden_master.py.
"""

import math

import pytest

from quantscore.calculator import amount_of_fixation, entry_volume_into_transaction


class TestAmountOfFixation:
    def test_pine_defaults_all_fives(self):
        # (1/5 - 1/5) * 5 * 5 = 0
        assert amount_of_fixation(5, 5, 5) == 0.0

    def test_hand_computed_mixed_inputs(self):
        # (1/4 - 1/8) * 10 * 8 = 0.125 * 80 = 10
        assert amount_of_fixation(entry_volume=10, entry_point=4, fixation_level=8) == 10.0

    def test_hand_computed_second_case(self):
        # (1/2 - 1/10) * 3 * 10 = 0.4 * 30 = 12
        # 1/10 is not exact in binary floating point (Pine doubles behave the
        # same way), so this one needs a tolerance instead of equality.
        result = amount_of_fixation(entry_volume=3, entry_point=2, fixation_level=10)
        assert result == pytest.approx(12.0, rel=1e-12)

    def test_zero_entry_point_is_na(self):
        # Pine: 1/0 = na, propagates
        assert math.isnan(amount_of_fixation(5, 0, 5))


class TestEntryVolume:
    def test_hand_computed_case(self):
        # loss_percent = (100 - 95) / 100 * 100 = 5   (a real percent)
        # entry_amount = 1000 / 5 * 1 / 2 = 200 / 2 = 100
        # entry_amount_currency = 100 / 100 = 1
        r = entry_volume_into_transaction(
            deposit_amount=1000, entry_price=100, stop=95, risk=1, margin_amount=2
        )
        assert r.loss_percent == 5.0
        assert r.entry_amount == 100.0
        assert r.entry_amount_currency == 1.0

    def test_live_formula_not_stale_file(self):
        # An earlier stale copy of the Pine source divided by (entry * 100),
        # giving 0.0005 here — Roman's LIVE STEM shows the conventional
        # percent (2026-07-06 screenshot; reference file since updated to his
        # current code). This pins the live behavior; if anyone reintroduces
        # the stale precedence, this must fail.
        r = entry_volume_into_transaction(1000, 100, 95, 1, 2)
        assert r.loss_percent == 5.0
        assert r.loss_percent != (100 - 95) / (100 * 100)   # the stale value

    def test_pine_defaults_divide_by_zero_is_na(self):
        # Defaults are all 5: loss_percent = (5-5)/5*100 = 0,
        # entry_amount = 5 / 0 -> na in Pine -> NaN here, and it propagates.
        r = entry_volume_into_transaction(5, 5, 5, 5, 5)
        assert r.loss_percent == 0.0
        assert math.isnan(r.entry_amount)
        assert math.isnan(r.entry_amount_currency)

    def test_zero_entry_price_is_na(self):
        # loss_percent = (0 - 5)/0 -> na, and na propagates through *100
        # and every downstream value.
        r = entry_volume_into_transaction(1000, 0, 5, 1, 2)
        assert math.isnan(r.loss_percent)
        assert math.isnan(r.entry_amount)
        assert math.isnan(r.entry_amount_currency)

    def test_left_to_right_evaluation(self):
        # entry_amount = ((deposit / loss) * risk) / margin, Pine's left-to-right order.
        # deposit=900, entry=10, stop=9 -> loss = (10-9)/10*100 = 10
        # entry_amount = 900 / 10 * 3 / 4 = 90 * 3 / 4 = 67.5
        r = entry_volume_into_transaction(900, 10, 9, 3, 4)
        assert r.entry_amount == 67.5
        # currency = 67.5 / 10
        assert r.entry_amount_currency == 6.75
