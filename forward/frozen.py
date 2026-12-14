"""THE FROZEN CONFIG — forward test, created 2026-07-31.

+------------------------------------------------------------------------+
| THIS FILE MUST NOT BE MODIFIED WHILE THE FORWARD TEST RUNS.            |
| If results disappoint, that is the finding — not a trigger to tune.    |
+------------------------------------------------------------------------+

PRE-REGISTERED 2026-07-31 (user sign-off in session, AskUserQuestion),
before the first live signal. Every choice below was made by RULE, not by
picking the best performer:

- ENTRY: trend-following envelope cross (walkforward.flip_signals): long on
  close crossing ABOVE the upper band, short BELOW the lower band.
- TREND VETO: pricema (backtest.trendfilter.trend_price_ma — close vs the
  200-day SMA of hourly closes). Longs only in UP regime, shorts only in
  DOWN, never in unknown. Chosen for ROBUSTNESS: consistent on both assets
  in Test C and the most standard definition of the three registered.
- STOP/EXIT: fix2.5+flip — 2.5% fixed stop, no profit target, stop-and-
  reverse on an opposite ALIGNED signal. Family-modal pick of Test C's
  pricema walk-forward windows (flip exits won 94/144 windows, fix2.5 the
  modal stop at 43/144) and independently the modal pick of Test A (30/89).
- COSTS: bybit tier (0.055% taker + 0.02% slippage), the realistic tier.
- ASSETS: BTC/USD + ETH/USD, Coinbase 1h — the feed every validated number
  came from. Judged POOLED; per-asset numbers reported but not judged.

Expected trade rate ~2-3/month pooled (frozen backtest: ~23/yr long-run,
recent regimes more active). Expected SHAPE: ~87% of trades are small
stop-outs; the edge lives in rare multi-week winners. A 15-20 trade losing
streak is statistically normal (~7% chance in any 20-trade stretch) and is
NOT grounds to touch this file.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from backtest import BacktestConfig

CREATED = "2026-07-31"

# Trades count toward the forward sample only from here on. Everything
# before this timestamp is backtest, no matter when it was simulated.
FORWARD_START = pd.Timestamp("2026-08-01 00:00", tz="UTC")

FROZEN_CONFIG = BacktestConfig(
    stop_method="fixed_pct", fixed_pct=0.025,
    tp_mode="none", on_signal_while_open="replace_opposite",
    fee_rate=0.00055, slippage_rate=0.0002,
)

# DataConfig kwargs per asset (source/exchange added by the runner).
ASSETS = {
    "BTC": dict(symbol="BTC/USD", start=datetime(2016, 3, 1)),
    "ETH": dict(symbol="ETH/USD", start=datetime(2016, 8, 1)),
}

# The frozen backtest of THIS exact config (Test C frozen table, bybit tier,
# 2017 -> 2026-07): what the forward test is expected to look like.
BASELINE = {
    "BTC": {"n": 101, "expectancy": 0.0926, "win_rate": 0.109,
            "profit_factor": 5.02},
    "ETH": {"n": 99, "expectancy": 0.0904, "win_rate": 0.141,
            "profit_factor": 5.02},
    "pooled": {"n": 200, "expectancy": 0.0915, "win_rate": 0.125,
               "profit_factor": 5.02},
}

# SUCCESS CRITERIA — judged on POOLED trades, written before the first
# signal so they cannot drift. min_n=40 because per-trade sd ~= 21%: the
# standard error at n=40 is ~3.3%, so the baseline edge (+9%) is detectable
# while a smaller sample cannot separate this fat-tailed distribution from
# luck. Thresholds sit well BELOW the baseline on purpose: a weaker-but-real
# edge still confirms.
CRITERIA = {
    "min_n": 40,
    "confirm": {"expectancy_gte": 0.03, "profit_factor_gte": 1.5},
    "refute": {"expectancy_lte": 0.0, "profit_factor_lte": 1.0},
    "early_refute": {"n_gte": 20, "expectancy_lte": -0.02},
    "inconclusive": ("between the confirm and refute bands at n>=40: ONE "
                     "6-month extension, re-judge once; still between -> "
                     "'not confirmed', the test ends"),
}
