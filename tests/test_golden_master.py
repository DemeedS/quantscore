"""Golden-master tests against the LIVE STEM indicator.

Two oracles, two gates:

1. CALCULATOR (active) — exact input->output values read off Roman's on-chart
   STEM table (screenshot, 2026-07-06). No CSV needed; runs always.
2. CHART DATA (skipped until tests/data/stem_golden.csv exists) — bands and
   signal bars against a TradingView export of STEM itself.

How to produce the chart CSV (see README for details):
  1. BTC 1h chart on TradingView, add STEM with ALL defaults except
     "Repainting Smoothing" = OFF.
  2. Scroll back so at least ~2000 bars are loaded (the first ~998 exported
     bars are consumed by the envelope warm-up and are not compared).
  3. Export chart data as CSV (includes OHLC + the 'Upper'/'Lower' plots and
     the 'Crossunder'/'Crossover' shape columns).
  4. Save it as tests/data/stem_golden.csv.

Band tolerance: TradingView exports finite precision and its float pipeline
differs slightly; RTOL/ATOL below are deliberately tight (0.01 on a ~100k
asset is sub-cent-percent). Signal bars must match exactly as a set.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantscore.calculator import entry_volume_into_transaction
from quantscore.config import QuantScoreConfig
from quantscore.signals import analyze

GOLDEN = Path(__file__).parent / "data" / "stem_golden.csv"
RTOL = 1e-6
ATOL = 0.01
WARMUP = 998  # envelope window + mae window - 2 with STEM defaults

chart_csv_required = pytest.mark.skipif(
    not GOLDEN.exists(),
    reason="golden master CSV not present yet (tests/data/stem_golden.csv)",
)


# ---------------------------------------------------------------------------
# 1. Calculator golden master — Roman's live on-chart table, 2026-07-06
# ---------------------------------------------------------------------------

class TestCalculatorGoldenMaster:
    """Inputs and outputs transcribed verbatim from the screenshot."""

    def test_live_stem_table_values(self):
        r = entry_volume_into_transaction(
            deposit_amount=10_000, entry_price=59_000, stop=55_000,
            risk=1, margin_amount=10,
        )
        # displayed on chart (10 decimals):
        assert r.loss_percent == pytest.approx(6.7796610169, abs=1e-9)
        assert r.entry_amount == pytest.approx(147.5, rel=1e-12)
        assert r.entry_amount_currency == pytest.approx(0.0025, rel=1e-12)
        # cross-check against exact fractions, full precision:
        assert r.loss_percent == pytest.approx(4000 / 59000 * 100, rel=1e-12)
        assert r.entry_amount == pytest.approx(10_000 / (4000 / 59000 * 100) / 10,
                                               rel=1e-12)

    def test_live_stem_short_case(self):
        # Short position (stop > entry) test case from Roman's chart, 2026-07-07.
        r = entry_volume_into_transaction(
            deposit_amount=1_000, entry_price=63_327, stop=66_108,
            risk=1, margin_amount=50,
        )
        # displayed on chart (10 decimals for loss_percent, 7 for amounts):
        assert r.loss_percent == pytest.approx(-4.3914917808, abs=1e-9)
        assert r.entry_amount == pytest.approx(-4.5542610572, abs=1e-9)
        assert r.entry_amount_currency == pytest.approx(-0.0000719166, abs=1e-10)
        # cross-check against exact fractions, full precision:
        assert r.loss_percent == pytest.approx(-2781 / 63327 * 100, rel=1e-12)
        assert r.entry_amount == pytest.approx(1_000 / (-2781 / 63327 * 100) / 50,
                                               rel=1e-12)


# ---------------------------------------------------------------------------
# 2. Chart-data golden master — pending Roman's Repainting-OFF export
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def golden():
    df = pd.read_csv(GOLDEN)
    df.columns = [c.strip().lower() for c in df.columns]
    required = {"open", "high", "low", "close"}
    missing = required - set(df.columns)
    assert not missing, f"golden CSV missing columns: {missing}"
    return df


@pytest.fixture(scope="module")
def ours(golden):
    return analyze(golden, QuantScoreConfig())


def _column(df, *names):
    for name in names:
        if name in df.columns:
            return df[name]
    pytest.fail(f"golden CSV has none of the expected columns: {names}")


@chart_csv_required
def test_enough_history_for_warmup(golden):
    assert len(golden) > WARMUP + 50, "export more bars: warm-up eats the first ~998"


@chart_csv_required
def test_upper_band_matches(golden, ours):
    tv = _column(golden, "upper").to_numpy(dtype=float)[WARMUP:]
    py = ours.frame["upper"].to_numpy()[WARMUP:]
    mask = ~np.isnan(tv)
    assert mask.any()
    np.testing.assert_allclose(py[mask], tv[mask], rtol=RTOL, atol=ATOL)


@chart_csv_required
def test_lower_band_matches(golden, ours):
    tv = _column(golden, "lower").to_numpy(dtype=float)[WARMUP:]
    py = ours.frame["lower"].to_numpy()[WARMUP:]
    mask = ~np.isnan(tv)
    assert mask.any()
    np.testing.assert_allclose(py[mask], tv[mask], rtol=RTOL, atol=ATOL)


@chart_csv_required
def test_long_signals_match_exactly(golden, ours):
    # STEM plots the ▲ 'Crossunder' shape at the bar's low on long signals.
    tv = _column(golden, "crossunder").to_numpy(dtype=float)
    tv_bars = set(np.flatnonzero(~np.isnan(tv)))
    py_bars = set(np.flatnonzero(ours.frame["direction"].to_numpy() == 1))
    tv_bars = {b for b in tv_bars if b >= WARMUP}
    py_bars = {b for b in py_bars if b >= WARMUP}
    assert py_bars == tv_bars


@chart_csv_required
def test_short_signals_match_exactly(golden, ours):
    tv = _column(golden, "crossover").to_numpy(dtype=float)
    tv_bars = set(np.flatnonzero(~np.isnan(tv)))
    py_bars = set(np.flatnonzero(ours.frame["direction"].to_numpy() == -1))
    tv_bars = {b for b in tv_bars if b >= WARMUP}
    py_bars = {b for b in py_bars if b >= WARMUP}
    assert py_bars == tv_bars
