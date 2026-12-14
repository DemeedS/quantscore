"""Forward-test plumbing: frozen values, append-only log, replay outcomes
against hand-derived arithmetic, card snapshot, delivery isolation.

The engine itself is pinned by tests/test_backtest_*.py — here we prove the
forward WRAPPER: the frozen file says what was signed off, the log never
mutates, replay filters/labels correctly, and a delivery failure cannot
block outcome logging.
"""

import pandas as pd
import pytest

from backtest.trendfilter import PRICEMA_WINDOW
from delivery.base import Delivery, DeliveryError
from forward import CRITERIA, FORWARD_START, FROZEN_CONFIG
from forward.card import format_forward_card
from forward.log import append_new, read_rows
from forward.replay import replay_asset
from quantscore.signals import Signal, TrendState
from run_forward import deliver_new_signals


def _df(n=8):
    idx = pd.date_range("2026-08-01", periods=n, freq="1h", tz="UTC")
    base = dict(open=100.0, high=101.0, low=99.0, close=100.0)
    return pd.DataFrame([dict(base) for _ in range(n)], index=idx)


def _sig(ts, direction) -> Signal:
    return Signal(timestamp=ts, direction=direction, entry=100.0,
                  envelope_upper=110.0, envelope_lower=90.0,
                  nearest_order_block=None,
                  trend_state=TrendState(swing="neutral", internal="neutral"),
                  confidence_0_10=5, factors_fired=())


def _trend(index, value=1):
    return pd.Series(value, index=index, dtype=int)


# ---------------------------------------------------------------------------
# 1. The frozen file says exactly what was signed off 2026-07-31.
# ---------------------------------------------------------------------------

def test_frozen_config_matches_signoff():
    c = FROZEN_CONFIG
    assert c.stop_method == "fixed_pct" and c.fixed_pct == 0.025
    assert c.tp_mode == "none" and c.on_signal_while_open == "replace_opposite"
    assert c.fee_rate == 0.00055 and c.slippage_rate == 0.0002
    # nothing else may be active
    assert (c.time_stop_bars is None and c.min_rr is None
            and c.min_confidence == 0 and c.trail_atr_mult is None
            and not c.breakeven)
    assert FORWARD_START == pd.Timestamp("2026-08-01 00:00", tz="UTC")
    assert PRICEMA_WINDOW == 200 * 24          # the registered veto window
    assert CRITERIA["min_n"] == 40
    assert CRITERIA["confirm"] == {"expectancy_gte": 0.03,
                                   "profit_factor_gte": 1.5}
    assert CRITERIA["refute"] == {"expectancy_lte": 0.0,
                                  "profit_factor_lte": 1.0}
    assert CRITERIA["early_refute"] == {"n_gte": 20, "expectancy_lte": -0.02}


# ---------------------------------------------------------------------------
# 2. Log: append-only, idempotent by key.
# ---------------------------------------------------------------------------

def test_log_idempotent_and_append_only(tmp_path):
    path = tmp_path / "log.jsonl"
    rows = [{"asset": "BTC", "timestamp": "t1", "x": 1},
            {"asset": "BTC", "timestamp": "t2", "x": 2}]
    assert append_new(path, rows, ("asset", "timestamp")) == rows
    first_bytes = path.read_text()
    # same rows again (plus one genuinely new): only the new one lands,
    # existing lines are byte-identical (append-only, never rewritten)
    more = rows + [{"asset": "ETH", "timestamp": "t1", "x": 3}]
    appended = append_new(path, more, ("asset", "timestamp"))
    assert appended == [more[2]]
    assert path.read_text().startswith(first_bytes)
    assert len(read_rows(path)) == 3


# ---------------------------------------------------------------------------
# 3. Replay: hand-derived stop-out arithmetic, open-position handling, veto
#    labeling.
# ---------------------------------------------------------------------------

def test_replay_stop_out_hand_check():
    df = _df()
    df.iloc[5, df.columns.get_loc("low")] = 97.0     # stop trades on bar 5
    sig = _sig(df.index[2], "long")
    sigs, trades, opens = replay_asset(
        "BTC", df, [sig], _trend(df.index), start=df.index[0])
    assert len(trades) == 1 and not opens
    t = trades[0]
    # entry: next-bar open slipped   = 100 * 1.0002            = 100.02
    # stop:  entry * (1 - 0.025)     = 97.5195
    # fill:  stop * (1 - 0.0002)     = 97.4999961
    # fees:  0.00055 * (100.02 + 97.4999961) = 0.1086359979
    # net:   (97.4999961 - 100.02) - fees    = -2.6286398979
    # net_return = net / 100.02 = -0.02628114  r = net / 2.5005 = -1.0512457
    assert t["exit_reason"] == "stop"
    assert t["entry_price"] == pytest.approx(100.02)
    assert t["exit_price"] == pytest.approx(97.4999961)
    assert t["net_return"] == pytest.approx(-0.02628114, abs=1e-8)
    assert t["r_multiple"] == pytest.approx(-1.0512457, abs=1e-7)


def test_replay_open_position_and_start_filter():
    df = _df()                                       # never hits the stop
    sig = _sig(df.index[2], "long")
    # start AFTER the signal: it is context from the frozen backtest
    _, trades, opens = replay_asset(
        "BTC", df, [sig], _trend(df.index), start=df.index[4])
    assert not trades                                # open, and pre-start
    assert len(opens) == 1 and opens[0]["pre_start"] is True
    assert opens[0]["exit_reason"] == "end_of_data"


def test_replay_veto_labels():
    df = _df()
    trend = _trend(df.index)
    trend.iloc[4] = -1
    trend.iloc[5] = 0
    signals = [_sig(df.index[2], "long"),            # regime +1: taken
               _sig(df.index[4], "long"),            # regime -1: counter
               _sig(df.index[5], "long")]            # regime  0: unknown
    sig_rows, _, _ = replay_asset("BTC", df, signals, trend,
                                  start=df.index[0])
    assert [r["veto"] for r in sig_rows] == ["", "counter_trend",
                                             "unknown_regime"]
    assert sig_rows[0]["stop_indicative"] == pytest.approx(97.5)  # 100*0.975
    assert sig_rows[0]["regime"] == 1


# ---------------------------------------------------------------------------
# 4. Card snapshot.
# ---------------------------------------------------------------------------

def test_card_snapshot():
    row = {"timestamp": "2026-08-01 14:00:00+00:00", "direction": "long",
           "entry_ref": 65432.1, "stop_indicative": 63796.2975,
           "regime": 1, "veto": ""}
    assert format_forward_card(row, "BTC/USD") == (
        "\U0001F7E2 LONG — BTC/USD  [forward test]\n"
        "2026-08-01 14:00:00+00:00\n"
        "\n"
        "Entry ref    65,432.10  (signal close; fill = next 1h open)\n"
        "Stop         63,796.30  (2.5% from fill)\n"
        "Target       none — exit on stop or opposite aligned signal\n"
        "Regime       UP (close above 200d SMA)\n"
        "\n"
        "FROZEN FORWARD TEST — paper only. Config immutable; see "
        "forward/frozen.py.")


# ---------------------------------------------------------------------------
# 5. Delivery: vetoed rows never sent; a failure warns but never raises.
# ---------------------------------------------------------------------------

class _Collect(Delivery):
    name = "collect"

    def __init__(self):
        self.sent = []

    def send(self, text):
        self.sent.append(text)


class _Broken(Delivery):
    name = "broken"

    def send(self, text):
        raise DeliveryError("boom")


def test_delivery_taken_only():
    rows = [{"timestamp": "t", "asset": "BTC", "direction": "long",
             "entry_ref": 1.0, "stop_indicative": 0.975, "regime": 1,
             "veto": ""},
            {"timestamp": "t2", "asset": "BTC", "direction": "short",
             "entry_ref": 1.0, "stop_indicative": 1.025, "regime": 1,
             "veto": "counter_trend"}]
    d = _Collect()
    deliver_new_signals(rows, d)
    assert len(d.sent) == 1 and "LONG" in d.sent[0]


def test_delivery_failure_never_raises(capsys):
    rows = [{"timestamp": "t", "asset": "ETH", "direction": "long",
             "entry_ref": 1.0, "stop_indicative": 0.975, "regime": 1,
             "veto": ""}]
    deliver_new_signals(rows, _Broken())          # must not raise
    assert "delivery failed" in capsys.readouterr().err
