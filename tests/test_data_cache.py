"""Cache behavior: full hit = zero network; partial hit fetches only the gap."""

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from data.base import DataSource
from data.cache import BarCache, cache_key, fetch_with_cache


class FakeSource(DataSource):
    """Serves a fixed synthetic grid and records every network call."""

    name = "fake"

    def __init__(self, n=2000, start="2025-01-01"):
        idx = pd.date_range(start, periods=n, freq="1h", tz="UTC")
        rng = np.random.default_rng(7)
        close = 100 + rng.standard_normal(n).cumsum()
        self.frame = pd.DataFrame(
            {"timestamp": idx, "open": close, "high": close + 1,
             "low": close - 1, "close": close, "volume": rng.uniform(1, 5, n)}
        )
        self.calls: list[tuple] = []

    def fetch(self, symbol, timeframe, start, end):
        self.calls.append((pd.Timestamp(start), pd.Timestamp(end)))
        ts = self.frame["timestamp"]
        return self.frame[(ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end))]


def _utc(*args):
    return datetime(*args, tzinfo=timezone.utc)


def test_first_call_fetches_and_persists(tmp_path):
    src, cache = FakeSource(), BarCache(tmp_path)
    out = fetch_with_cache(src, "BTC/USD", "1h", _utc(2025, 1, 10), _utc(2025, 1, 20), cache)
    assert len(src.calls) == 1
    assert len(out) == 240                              # 10 days of hourly bars
    assert out.index[0] == pd.Timestamp("2025-01-10", tz="UTC")
    assert (tmp_path / cache_key("fake", None, "BTC/USD", "1h")).exists()


def test_repeat_call_makes_no_network_request(tmp_path):
    src, cache = FakeSource(), BarCache(tmp_path)
    args = (src, "BTC/USD", "1h", _utc(2025, 1, 10), _utc(2025, 1, 20), cache)
    first = fetch_with_cache(*args)
    second = fetch_with_cache(*args)
    assert len(src.calls) == 1                          # second call: cache only
    pd.testing.assert_frame_equal(first, second)


def test_subrange_call_makes_no_network_request(tmp_path):
    src, cache = FakeSource(), BarCache(tmp_path)
    fetch_with_cache(src, "BTC/USD", "1h", _utc(2025, 1, 10), _utc(2025, 1, 20), cache)
    out = fetch_with_cache(src, "BTC/USD", "1h", _utc(2025, 1, 12), _utc(2025, 1, 14), cache)
    assert len(src.calls) == 1
    assert len(out) == 48


def test_tail_extension_fetches_only_missing_range(tmp_path):
    src, cache = FakeSource(), BarCache(tmp_path)
    fetch_with_cache(src, "BTC/USD", "1h", _utc(2025, 1, 10), _utc(2025, 1, 20), cache)
    out = fetch_with_cache(src, "BTC/USD", "1h", _utc(2025, 1, 10), _utc(2025, 1, 25), cache)
    assert len(src.calls) == 2
    tail_start, _ = src.calls[1]
    assert tail_start == pd.Timestamp("2025-01-20", tz="UTC")  # not refetching the head
    assert len(out) == 360


def test_head_extension_fetches_only_missing_range(tmp_path):
    src, cache = FakeSource(), BarCache(tmp_path)
    fetch_with_cache(src, "BTC/USD", "1h", _utc(2025, 1, 10), _utc(2025, 1, 20), cache)
    out = fetch_with_cache(src, "BTC/USD", "1h", _utc(2025, 1, 5), _utc(2025, 1, 20), cache)
    assert len(src.calls) == 2
    head_start, head_end = src.calls[1]
    assert head_end == pd.Timestamp("2025-01-10", tz="UTC")
    assert len(out) == 360


def test_cache_key_is_filesystem_safe():
    key = cache_key("ccxt", "bybit", "BTC/USDT:USDT", "1h")
    assert "/" not in key and ":" not in key
    assert key.endswith(".parquet")


def test_different_symbols_do_not_collide(tmp_path):
    src, cache = FakeSource(), BarCache(tmp_path)
    fetch_with_cache(src, "BTC/USD", "1h", _utc(2025, 1, 10), _utc(2025, 1, 12), cache)
    fetch_with_cache(src, "ETH/USD", "1h", _utc(2025, 1, 10), _utc(2025, 1, 12), cache)
    assert len(src.calls) == 2                          # no false cache hit
