"""Delivery layer: card snapshot, mocked Telegram, interface conformance.
No test here may touch the network or read a real .env."""

from datetime import datetime, timezone
from io import StringIO

import pytest

from delivery import (ConsoleDelivery, Delivery, DeliveryError,
                      TelegramDelivery, format_signal, make_delivery)
from quantscore import FactorHit, Signal, TrendState


def make_sig(direction="long", confidence=3, factors=(), ts=None):
    return Signal(
        timestamp=ts or datetime(2026, 7, 4, 20, 0, tzinfo=timezone.utc),
        direction=direction, entry=59321.50,
        envelope_upper=61904.20, envelope_lower=57123.40,
        nearest_order_block=None,
        trend_state=TrendState(swing="bearish", internal="neutral"),
        confidence_0_10=confidence, factors_fired=tuple(factors),
    )


FACTORS = (
    FactorHit("location", 2.0, "close 59321.50 inside discount zone (boundary 60102.11)"),
    FactorHit("stretch", 2.0, "865.51 beyond band = 2.26 ATR"),
    FactorHit("counter_trend", -2.0, "long against bearish swing structure"),
    FactorHit("vol_spike", -1.0, "fast ATR 512.20 > 1.5 x avg 301.15"),
)


# ------------------------------------------------------------ format card ----

def test_long_card_exact_snapshot():
    expected = (
        "\U0001F7E2 LONG — BTC/USD\n"
        "2026-07-04 20:00 UTC\n"
        "\n"
        "Entry        59,321.50\n"
        "Take-profit  61,904.20  (upper band)\n"
        "Stop         —\n"
        "Confidence   3/10\n"
        "\n"
        "Factors:\n"
        "  +2.0  location — close 59321.50 inside discount zone (boundary 60102.11)\n"
        "  +2.0  stretch — 865.51 beyond band = 2.26 ATR\n"
        "  -2.0  counter_trend — long against bearish swing structure\n"
        "  -1.0  vol_spike — fast ATR 512.20 > 1.5 x avg 301.15\n"
        "\n"
        "Trend: swing bearish / internal neutral"
    )
    assert format_signal(make_sig(factors=FACTORS), symbol="BTC/USD") == expected


def test_short_card_uses_lower_band_and_stop():
    card = format_signal(make_sig("short"), symbol="BTC/USD", stop=63500.0)
    assert "\U0001F534 SHORT — BTC/USD" in card
    assert "Take-profit  57,123.40  (lower band)" in card
    assert "Stop         63,500.00" in card
    assert "  (none fired)" in card


def test_flat_card_says_no_setup():
    card = format_signal(make_sig("flat", confidence=0), symbol="BTC/USD")
    assert "FLAT — BTC/USD" in card
    assert "No setup — envelope not crossed on this bar." in card
    assert "Entry" not in card            # no trade fields on a flat card
    assert "Trend: swing bearish / internal neutral" in card


def test_naive_timestamp_rendered_as_is():
    card = format_signal(make_sig(ts=datetime(2026, 7, 4, 20, 0)), symbol="X")
    assert "2026-07-04 20:00 UTC" in card


# ------------------------------------------------------------- adapters ----

class FakeResp:
    def __init__(self, status_code=200, body=None):
        self.status_code = status_code
        self._body = body if body is not None else {"ok": True}

    def json(self):
        return self._body


class FakeSession:
    def __init__(self, resp=None, exc=None):
        self.resp, self.exc, self.calls = resp or FakeResp(), exc, []

    def post(self, url, json=None, timeout=None):
        self.calls.append({"url": url, "json": json, "timeout": timeout})
        if self.exc:
            raise self.exc
        return self.resp


def test_telegram_sends_expected_payload():
    session = FakeSession()
    d = TelegramDelivery(token="TOKEN123", chat_id="42",
                         session=session, load_env=False)
    d.send("the card")
    [call] = session.calls
    assert call["url"] == "https://api.telegram.org/botTOKEN123/sendMessage"
    assert call["json"]["chat_id"] == "42"
    assert call["json"]["text"] == "the card"


def test_telegram_api_rejection_raises_without_leaking_token():
    session = FakeSession(resp=FakeResp(401, {"ok": False,
                                              "description": "Unauthorized"}))
    d = TelegramDelivery(token="SECRETTOKEN", chat_id="42",
                         session=session, load_env=False)
    with pytest.raises(DeliveryError) as err:
        d.send("card")
    assert "Unauthorized" in str(err.value)
    assert "SECRETTOKEN" not in str(err.value)


def test_telegram_network_failure_raises():
    session = FakeSession(exc=ConnectionError("boom"))
    d = TelegramDelivery(token="T", chat_id="42",
                         session=session, load_env=False)
    with pytest.raises(DeliveryError, match="boom"):
        d.send("card")


def test_telegram_missing_credentials_raises(monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    with pytest.raises(DeliveryError, match="credentials missing"):
        TelegramDelivery(load_env=False)


def test_console_delivery_writes_card():
    out = StringIO()
    ConsoleDelivery(stream=out).send("the card")
    assert "the card" in out.getvalue()


def test_adapters_satisfy_interface():
    assert issubclass(TelegramDelivery, Delivery)
    assert issubclass(ConsoleDelivery, Delivery)
    with pytest.raises(TypeError):
        Delivery()                        # abstract: send() is required


# ---------------------------------------------------------- make_delivery ----

def test_make_delivery_falls_back_to_console(monkeypatch):
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: None)
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    assert isinstance(make_delivery(), ConsoleDelivery)


def test_make_delivery_prefers_telegram(monkeypatch):
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: None)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "T")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    assert isinstance(make_delivery(), TelegramDelivery)
