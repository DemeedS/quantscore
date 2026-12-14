"""Pipeline-level no-lookahead: signals computed from data truncated at bar t
must be identical to the full run's signals up to t.

quantscore already proves this property for its own math
(tests/test_no_lookahead.py); this test proves the DATA PIPELINE preserves it —
that fetching, caching, cleaning, and window slicing never let a later bar
change an earlier one. Runs entirely offline on synthetic data.
"""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from data import DataConfig, load_bars
from data.base import DataSource
from quantscore import analyze

GRID_START = datetime(2025, 1, 1, tzinfo=timezone.utc)
N = 1500
WARMUP = 1100


class SyntheticSource(DataSource):
    """Deterministic random walk with two engineered shocks after warm-up so
    the envelope actually gets crossed and signals exist to compare."""

    name = "synthetic"

    def __init__(self):
        rng = np.random.default_rng(42)
        steps = rng.standard_normal(N)
        steps[1150:1160] -= 4.0        # sharp sell-off -> crossunder(lower)
        steps[1290:1300] += 4.0        # sharp rally    -> crossover(upper)
        close = 1000 + steps.cumsum()
        idx = pd.date_range(GRID_START, periods=N, freq="1h", tz="UTC")
        spread = np.abs(rng.standard_normal(N)) * 0.5
        self.frame = pd.DataFrame(
            {"timestamp": idx,
             "open": np.r_[close[0], close[:-1]],
             "high": np.maximum(close, np.r_[close[0], close[:-1]]) + spread,
             "low": np.minimum(close, np.r_[close[0], close[:-1]]) - spread,
             "close": close,
             "volume": rng.uniform(1, 9, N)}
        )

    def fetch(self, symbol, timeframe, start, end):
        ts = self.frame["timestamp"]
        return self.frame[(ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end))]


def _cfg(end_bar: int, cache_dir) -> DataConfig:
    return DataConfig(
        symbol="TEST", timeframe="1h", warmup_bars=WARMUP,
        start=GRID_START + timedelta(hours=WARMUP),
        end=GRID_START + timedelta(hours=end_bar),
        cache_dir=cache_dir,
    )


def test_truncated_pipeline_matches_full_run(tmp_path):
    src = SyntheticSource()

    df_full = load_bars(_cfg(N, tmp_path / "full"), source=src)
    result_full = analyze(df_full)

    # The comparison is meaningless if nothing fires — the shocks guarantee it.
    assert len(result_full.signals) > 0, "synthetic data produced no signals"
    directions = {s.direction for s in result_full.signals}
    assert directions == {"long", "short"}

    for end_bar in (1350, 1450):
        cutoff = GRID_START + timedelta(hours=end_bar)
        df_part = load_bars(_cfg(end_bar, tmp_path / f"part{end_bar}"), source=src)
        result_part = analyze(df_part)

        # Bars: every row the truncated run produced must equal the full run's.
        pd.testing.assert_frame_equal(
            result_full.frame.loc[: df_part.index[-1]], result_part.frame
        )
        # Signals: field-for-field identical up to the truncation point.
        full_upto = [s for s in result_full.signals
                     if s.timestamp <= df_part.index[-1]]
        assert full_upto == result_part.signals


def test_no_signal_inside_warmup(tmp_path):
    src = SyntheticSource()
    df = load_bars(_cfg(N, tmp_path / "w"), source=src)
    result = analyze(df)
    # Structural guarantee (envelope is NaN), verified rather than trusted:
    warmup_end = df.index[997]
    assert all(s.timestamp > warmup_end for s in result.signals)
