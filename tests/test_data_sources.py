"""Source adapters with mocked network — no test here may hit a live API."""

from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from data import DataConfig, clean, make_source
from data.alpaca_source import AlpacaSource, _alpaca_timeframe
from data.ccxt_source import CcxtSource


def _utc(*args):
    return datetime(*args, tzinfo=timezone.utc)


# ---------------------------------------------------------------- alpaca ----

class FakeAlpacaClient:
    """Mimics CryptoHistoricalDataClient.get_crypto_bars: records the request,
    returns a BarSet-like object whose .df has alpaca's (symbol, timestamp)
    MultiIndex and extra columns (trade_count, vwap)."""

    def __init__(self, n=48, start="2025-01-01"):
        ts = pd.date_range(start, periods=n, freq="1h", tz="UTC")
        idx = pd.MultiIndex.from_product([["BTC/USD"], ts],
                                         names=["symbol", "timestamp"])
        rng = np.random.default_rng(1)
        close = 50_000 + rng.standard_normal(n).cumsum() * 100
        self._df = pd.DataFrame(
            {"open": close, "high": close + 50, "low": close - 50,
             "close": close, "volume": rng.uniform(1, 9, n),
             "trade_count": 100, "vwap": close},
            index=idx,
        )
        self.requests = []

    def get_crypto_bars(self, request):
        self.requests.append(request)
        return SimpleNamespace(df=self._df)


def test_alpaca_flattens_multiindex_to_canonical():
    src = AlpacaSource(client=FakeAlpacaClient())
    raw = src.fetch("BTC/USD", "1h", _utc(2025, 1, 1), _utc(2025, 1, 3))
    out = clean(raw)
    assert len(out) == 48
    assert out.index[0] == pd.Timestamp("2025-01-01", tz="UTC")
    assert list(out.columns) == ["open", "high", "low", "close", "volume"]


def test_alpaca_request_end_is_exclusive():
    client = FakeAlpacaClient()
    AlpacaSource(client=client).fetch("BTC/USD", "1h",
                                      _utc(2025, 1, 1), _utc(2025, 1, 3))
    req = client.requests[0]

    # alpaca-py normalizes aware datetimes to NAIVE UTC inside the request
    # object, so re-attach UTC before comparing.
    def as_utc(dt):
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt

    assert as_utc(req.start) == _utc(2025, 1, 1)
    assert as_utc(req.end) < _utc(2025, 1, 3)  # alpaca end is inclusive; we back off


def test_alpaca_empty_response_raises():
    client = FakeAlpacaClient()
    client._df = client._df.iloc[0:0]
    with pytest.raises(RuntimeError, match="no bars"):
        AlpacaSource(client=client).fetch("BTC/USD", "1h",
                                          _utc(2025, 1, 1), _utc(2025, 1, 3))


def test_alpaca_timeframe_mapping():
    from alpaca.data.timeframe import TimeFrameUnit

    tf = _alpaca_timeframe("1h")
    assert tf.amount == 1 and tf.unit == TimeFrameUnit.Hour
    tf = _alpaca_timeframe("15m")
    assert tf.amount == 15 and tf.unit == TimeFrameUnit.Minute
    with pytest.raises(ValueError):
        _alpaca_timeframe("2w")


# ------------------------------------------------------------------ ccxt ----

class FakeExchange:
    """Serves a synthetic hourly grid in pages of `page_size` candles."""

    def __init__(self, n=250, start_ms=1735689600000, page_size=100):  # 2025-01-01
        self.rows = []
        for i in range(n):
            ms = start_ms + i * 3_600_000
            px = 50_000 + i
            self.rows.append([ms, px, px + 10, px - 10, px + 1, 5.0])
        self.page_size = page_size
        self.calls = 0

    def fetch_ohlcv(self, symbol, timeframe, since=None, limit=None):
        self.calls += 1
        page = [r for r in self.rows if r[0] >= since]
        return page[: min(limit or self.page_size, self.page_size)]


def test_ccxt_paginates_and_respects_end():
    ex = FakeExchange(n=250, page_size=100)
    src = CcxtSource("bybit", exchange_factory=lambda name: ex)
    raw = src.fetch("BTC/USDT:USDT", "1h",
                    _utc(2025, 1, 1), _utc(2025, 1, 9))     # wants 192 bars
    out = clean(raw)
    assert ex.calls >= 2                                    # forced pagination
    assert len(out) == 192
    assert out.index[0] == pd.Timestamp("2025-01-01", tz="UTC")
    assert out.index[-1] == pd.Timestamp("2025-01-08 23:00", tz="UTC")


def test_ccxt_falls_back_on_geoblock(caplog):
    good = FakeExchange()

    def factory(name):
        if name == "bybit":
            raise PermissionError("403: this service is unavailable in your region")
        return good

    src = CcxtSource("bybit", fallbacks=("kraken",), exchange_factory=factory)
    with caplog.at_level("WARNING", logger="data"):
        raw = src.fetch("BTC/USDT:USDT", "1h", _utc(2025, 1, 1), _utc(2025, 1, 2))
    assert len(clean(raw)) == 24
    assert any("FALLBACK" in m for m in caplog.messages)    # loud, unmissable
    assert any("bybit failed" in m for m in caplog.messages)


def test_ccxt_all_exchanges_failing_raises_with_details():
    def factory(name):
        raise ConnectionError(f"{name} unreachable")

    src = CcxtSource("bybit", fallbacks=("okx",), exchange_factory=factory)
    with pytest.raises(RuntimeError, match="bybit.*okx"):
        src.fetch("BTC/USDT:USDT", "1h", _utc(2025, 1, 1), _utc(2025, 1, 2))


def test_ccxt_requires_exchange():
    with pytest.raises(ValueError, match="explicit exchange"):
        CcxtSource("")


# ------------------------------------------------------------ make_source ----

def test_make_source_ccxt_without_exchange_raises():
    with pytest.raises(ValueError, match="exchange"):
        make_source(DataConfig(source="ccxt"))


def test_make_source_unknown_raises():
    with pytest.raises(ValueError, match="unknown source"):
        make_source(DataConfig(source="yahoo"))
