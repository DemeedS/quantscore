"""AlpacaSource: historical crypto bars via alpaca-py.

Auth: reads ALPACA_API_KEY / ALPACA_SECRET_KEY from the environment (a .env
file is loaded if present — see .env.example). Alpaca serves historical
crypto data WITHOUT keys too (lower rate limits), so this source works out
of the box; keys are picked up automatically once you add them.

Alpaca's bar timestamps are bar OPEN times in UTC, matching the pipeline's
canonical labeling. The SDK paginates internally.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta

import pandas as pd

from .base import DataSource

logger = logging.getLogger("data")


def _alpaca_timeframe(timeframe: str):
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

    amount, unit = int(timeframe[:-1]), timeframe[-1]
    units = {"m": TimeFrameUnit.Minute, "h": TimeFrameUnit.Hour, "d": TimeFrameUnit.Day}
    if unit not in units:
        raise ValueError(f"cannot map timeframe {timeframe!r} to an Alpaca TimeFrame")
    return TimeFrame(amount, units[unit])


class AlpacaSource(DataSource):
    name = "alpaca"

    def __init__(self, client=None):
        self._client = client          # injected in tests; real one built lazily

    def _get_client(self):
        if self._client is None:
            from dotenv import load_dotenv
            load_dotenv()
            from alpaca.data.historical import CryptoHistoricalDataClient

            key = os.getenv("ALPACA_API_KEY")
            secret = os.getenv("ALPACA_SECRET_KEY")
            if key and secret:
                logger.info("alpaca: using API keys from environment")
                self._client = CryptoHistoricalDataClient(key, secret)
            else:
                logger.info("alpaca: no keys found, using keyless access "
                            "(rate-limited; add keys via .env when ready)")
                self._client = CryptoHistoricalDataClient()
        return self._client

    def fetch(self, symbol: str, timeframe: str,
              start: datetime, end: datetime) -> pd.DataFrame:
        from alpaca.data.requests import CryptoBarsRequest

        # Alpaca's `end` is inclusive; our contract is [start, end).
        request = CryptoBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=_alpaca_timeframe(timeframe),
            start=start,
            end=end - timedelta(seconds=1),
        )
        bars = self._get_client().get_crypto_bars(request)
        df = bars.df
        if df.empty:
            raise RuntimeError(
                f"alpaca returned no bars for {symbol} {timeframe} {start} -> {end}"
            )
        # alpaca-py returns a (symbol, timestamp) MultiIndex.
        df = df.reset_index()
        got = df["timestamp"].min(), df["timestamp"].max()
        logger.info("alpaca: %d bars %s -> %s", len(df), got[0], got[1])
        return df[["timestamp", "open", "high", "low", "close", "volume"]]
