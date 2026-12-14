"""Integration tests for the signal orchestrator (API contract level)."""

import numpy as np
import pandas as pd
import pytest

from quantscore.config import EnvelopeConfig, QuantScoreConfig, ScoreConfig, SMCConfig
from quantscore.signals import analyze, latest_signal, nearest_order_block
from quantscore.smc import OrderBlock

from .test_no_lookahead import CFG, make_df


@pytest.fixture(scope="module")
def df():
    return make_df()


@pytest.fixture(scope="module")
def result(df):
    return analyze(df, CFG)


class TestSignalContract:
    def test_signals_exist_exactly_on_cross_bars(self, df, result):
        cross_ts = set(df.index[result.frame["direction"] != 0])
        assert {s.timestamp for s in result.signals} == cross_ts
        assert len(result.signals) == len(cross_ts)

    def test_entry_is_signal_bar_close(self, df, result):
        for s in result.signals:
            assert s.entry == df.loc[s.timestamp, "close"]

    def test_direction_mapping(self, result):
        for s in result.signals:
            d = result.frame.loc[s.timestamp, "direction"]
            assert s.direction == ("long" if d == 1 else "short")

    def test_confidence_bounds_and_auditability(self, result):
        for s in result.signals:
            assert 0 <= s.confidence_0_10 <= 10
            # the score must equal the clamped, half-up-rounded factor sum
            total = sum(f.points for f in s.factors_fired)
            assert s.confidence_0_10 == min(10, max(0, int(np.floor(total + 0.5))))

    def test_bands_match_frame(self, result):
        for s in result.signals:
            row = result.frame.loc[s.timestamp]
            assert s.envelope_upper == row["upper"]
            assert s.envelope_lower == row["lower"]

    def test_no_signals_during_warmup(self, result):
        warmup = CFG.envelope.window + CFG.envelope.mae_window - 2
        assert (result.frame["direction"].to_numpy()[:warmup] == 0).all()

    def test_nearest_ob_direction_matches_signal(self, result):
        for s in result.signals:
            if s.nearest_order_block is not None:
                want = 1 if s.direction == "long" else -1
                assert s.nearest_order_block.direction == want

    def test_missing_columns_rejected(self):
        with pytest.raises(ValueError, match="missing OHLC"):
            analyze(pd.DataFrame({"close": [1.0, 2.0]}), CFG)


class TestNearestOrderBlock:
    OBS = (
        OrderBlock(top=105.0, btm=103.0, bar=9, direction=1, kind="internal"),
        OrderBlock(top=99.0, btm=95.0, bar=5, direction=1, kind="swing"),
        OrderBlock(top=120.0, btm=118.0, bar=7, direction=-1, kind="swing"),
    )

    def test_inside_wins(self):
        ob = nearest_order_block(self.OBS, 1, 98.0)  # inside the swing block
        assert ob is not None and ob.btm == 95.0

    def test_nearest_edge_when_outside(self):
        # close 101: gap 2 to [103,105], gap 2 to [95,99] -> tie, newest-first wins
        ob = nearest_order_block(self.OBS, 1, 101.0)
        assert ob is not None and ob.kind == "internal"
        # close 100: gap 3 to internal, gap 1 to swing
        ob = nearest_order_block(self.OBS, 1, 100.0)
        assert ob is not None and ob.kind == "swing"

    def test_direction_filter(self):
        ob = nearest_order_block(self.OBS, -1, 100.0)
        assert ob is not None and ob.direction == -1
        assert nearest_order_block(self.OBS[:2], -1, 100.0) is None
