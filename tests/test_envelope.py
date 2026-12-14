"""Component tests for the endpoint Nadaraya-Watson envelope.

Expected values were computed by hand / with explicit one-off arithmetic
(see comments), never by running the module under test.
"""

import numpy as np
import pytest

from quantscore.config import EnvelopeConfig
from quantscore.envelope import (
    compute_envelope,
    crossover,
    crossunder,
    envelope_signals,
    gauss,
)


class TestGauss:
    # exp(-x^2 / (2 * h^2)) evaluated independently with h=8
    def test_reference_values(self):
        assert gauss(0, 8) == 1.0
        assert gauss(1, 8) == pytest.approx(0.992217938260244, abs=1e-15)
        assert gauss(8, 8) == pytest.approx(0.606530659712633, abs=1e-15)   # exp(-1/2)
        assert gauss(16, 8) == pytest.approx(0.135335283236613, abs=1e-15)  # exp(-2)

    def test_symmetry_and_array_input(self):
        xs = gauss(np.array([-3, 3]), 8.0)
        assert xs[0] == xs[1]


class TestEndpointEstimate:
    # window=3, h=1: weights = [1, exp(-1/2), exp(-2)], den = 1.7418659429492460
    # src = [10, 11, 12]:
    #   out[2] = (12*1 + 11*0.6065306597126334 + 10*0.1353352832366127) / den
    #          = 11.496401413819125
    #   out[3] for src=[10,11,12,13] = 12.496401413819127
    CFG = EnvelopeConfig(bandwidth=1.0, window=3, mae_window=2, mult=3.0)

    def test_hand_computed_endpoint(self):
        env = compute_envelope(np.array([10.0, 11.0, 12.0]), self.CFG)
        assert env.out[2] == pytest.approx(11.496401413819125, abs=1e-12)

    def test_warmup_is_nan(self):
        env = compute_envelope(np.array([10.0, 11.0, 12.0, 13.0]), self.CFG)
        assert np.isnan(env.out[:2]).all()
        assert env.out[3] == pytest.approx(12.496401413819127, abs=1e-12)

    def test_mae_hand_computed(self):
        # residuals: |12 - out[2]| and |13 - out[3]|; mae[3] = mult * mean of the two
        # = 3 * (0.503598586180875 + 0.503598586180873) / 2 = 1.510795758542621
        env = compute_envelope(np.array([10.0, 11.0, 12.0, 13.0]), self.CFG)
        assert np.isnan(env.mae[:3]).all()  # needs 2 residuals, first at t=2
        assert env.mae[3] == pytest.approx(1.510795758542621, abs=1e-12)
        assert env.upper[3] == pytest.approx(12.496401413819127 + 1.510795758542621, abs=1e-12)
        assert env.lower[3] == pytest.approx(12.496401413819127 - 1.510795758542621, abs=1e-12)

    def test_default_warmup_length(self):
        # With Pine defaults, out is NaN until bar 499 and mae until bar 997.
        cfg = EnvelopeConfig()
        close = np.linspace(100, 200, 1100)
        env = compute_envelope(close, cfg)
        assert np.isnan(env.out[498]) and not np.isnan(env.out[499])
        assert np.isnan(env.mae[996]) and not np.isnan(env.mae[997])

    def test_endpoint_is_causal(self):
        # The value at bar t must not change when future bars are appended.
        rng = np.random.default_rng(7)
        close = 100 + np.cumsum(rng.normal(0, 1, 60))
        cfg = EnvelopeConfig(bandwidth=2.0, window=10, mae_window=10)
        full = compute_envelope(close, cfg)
        trunc = compute_envelope(close[:40], cfg)
        np.testing.assert_allclose(full.out[:40], trunc.out, equal_nan=True)
        np.testing.assert_allclose(full.mae[:40], trunc.mae, equal_nan=True)


class TestCrossSemantics:
    def test_crossover_strict_definition(self):
        a = np.array([1.0, 3.0, 4.0, 4.0])
        b = np.array([2.0, 2.0, 2.0, 2.0])
        # bar1: a>b now, a<=b before -> cross; bar2: a>b both bars -> no cross
        assert list(crossover(a, b)) == [False, True, False, False]

    def test_crossover_equality_on_previous_bar_counts(self):
        # Pine: previous bar a <= b (equality included)
        a = np.array([2.0, 3.0])
        b = np.array([2.0, 2.0])
        assert list(crossover(a, b)) == [False, True]

    def test_crossunder_mirror(self):
        a = np.array([3.0, 1.0, 1.0])
        b = np.array([2.0, 2.0, 2.0])
        assert list(crossunder(a, b)) == [False, True, False]

    def test_nan_never_crosses(self):
        a = np.array([np.nan, 3.0, 1.0])
        b = np.array([2.0, 2.0, np.nan])
        assert not crossover(a, b).any()
        assert not crossunder(a, b).any()


class TestEnvelopeSignals:
    def test_long_short_direction(self):
        # Build a fake envelope directly to isolate the signal logic.
        n = 6
        close = np.array([10.0, 8.0, 10.0, 10.0, 13.0, 12.0])
        lower = np.full(n, 9.0)
        upper = np.full(n, 12.0)
        from quantscore.envelope import EnvelopeResult

        env = EnvelopeResult(out=(upper + lower) / 2, mae=(upper - lower) / 2,
                             upper=upper, lower=lower)
        d = envelope_signals(close, env)
        # bar1: close 10->8 crosses under 9 -> long (+1)
        # bar4: close 10->13 crosses over 12 -> short (-1)
        assert list(d) == [0, 1, 0, 0, -1, 0]
