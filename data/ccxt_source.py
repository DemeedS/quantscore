"""CcxtSource: historical bars from any ccxt exchange.

Purpose: match Roman's TradingView feed for golden-master validation, so the
exchange AND symbol are always explicit — there is deliberately no default
until his chart symbol is confirmed (BYBIT:BTCUSDT.P vs spot, etc.).

Geo-blocking: Bybit (and Binance global) reject US IPs. On a failed fetch the
error is logged loudly and the next exchange in `fallbacks` is tried with the
same symbol/timeframe. A fallback feed is NOT the golden-master feed — the
log makes it unmissable which exchange actually served the data.

ccxt's fetch_ohlcv returns at most ~1000 candles per call; this source
paginates by advancing `since` past the last received bar.
"""

from __future__ import annotations

import logging
from datetime import datetime

import pandas as pd

from .base import DataSource
from .config import bar_delta

logger = logging.getLogger("data")

_PAGE_LIMIT = 1000


def _default_factory(exchange_name: str):
    import ccxt

    if not hasattr(ccxt, exchange_name):
        raise ValueError(f"unknown ccxt exchange: {exchange_name!r}")
    return getattr(ccxt, exchange_name)({"enableRateLimit": True})


class CcxtSource(DataSource):
    name = "ccxt"

    def __init__(self, exchange: str, fallbacks: tuple[str, ...] = (),
                 exchange_factory=None):
        if not exchange:
            raise ValueError(
                "CcxtSource requires an explicit exchange (no default until "
                "Roman's chart symbol is confirmed)"
            )
        self.exchange = exchange
        self.fallbacks = tuple(fallbacks)
        self._factory = exchange_factory or _default_factory

    def fetch(self, symbol: str, timeframe: str,
              start: datetime, end: datetime) -> pd.DataFrame:
        errors: list[str] = []
        chain = (self.exchange, *self.fallbacks)
        for i, name in enumerate(chain):
            try:
                df = self._fetch_from(name, symbol, timeframe, start, end)
            except Exception as exc:  # ccxt raises many exchange-specific types
                more = "; trying next fallback" if i + 1 < len(chain) else ""
                logger.warning(
                    "ccxt: %s failed for %s (%s: %s) — possibly geo-blocked%s",
                    name, symbol, type(exc).__name__, exc, more,
                )
                errors.append(f"{name}: {type(exc).__name__}: {exc}")
                continue
            if name != self.exchange:
                logger.warning(
                    "ccxt: data served by FALLBACK exchange %r, not %r — "
                    "do NOT use this run for golden-master comparison",
                    name, self.exchange,
                )
            return df
        raise RuntimeError(
            "ccxt: all exchanges failed for "
            f"{symbol} {timeframe}: " + " | ".join(errors)
        )

    def _fetch_from(self, exchange_name: str, symbol: str, timeframe: str,
                    start: datetime, end: datetime) -> pd.DataFrame:
        ex = self._factory(exchange_name)
        delta_ms = int(bar_delta(timeframe).total_seconds() * 1000)
        since = int(pd.Timestamp(start).timestamp() * 1000)
        end_ms = int(pd.Timestamp(end).timestamp() * 1000)

        rows: list[list] = []
        while since < end_ms:
            page = ex.fetch_ohlcv(symbol, timeframe, since=since, limit=_PAGE_LIMIT)
            if not page:
                break
            rows.extend(r for r in page if r[0] < end_ms)
            last = page[-1][0]
            if last + delta_ms <= since:      # no forward progress: stop
                break
            since = last + delta_ms
        if not rows:
            raise RuntimeError(
                f"{exchange_name} returned no bars for {symbol} {timeframe}"
            )
        df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low",
                                         "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        logger.info("ccxt/%s: %d bars %s -> %s", exchange_name, len(df),
                    df["timestamp"].min(), df["timestamp"].max())
        return df
