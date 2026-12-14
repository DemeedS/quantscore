"""Walk-forward validation: select on TRAIN, apply FROZEN to the next TEST.

Every discretionary knob here was PRE-REGISTERED on 2026-07-30, before any
out-of-sample number had been seen (AskUserQuestion, this session). Changing
them after looking at results re-introduces exactly the selection bias this
module exists to measure. The registered decisions:

- SPLITS: 12-month train -> 3-month test, stepped 3 months (calendar
  offsets). The test window starts exactly where the train window ends;
  trailing data shorter than a full test window is dropped.
- SELECTION: highest per-trade expectancy on the train window among configs
  with >= MIN_TRAIN_TRADES (10) train trades. Ties keep the FIRST config in
  matrix order (deterministic). If no config qualifies, the split is SKIPPED
  and reported — selecting on fewer trades would be selecting on noise.
- VISIBILITY: train simulations see df[: test_start) only — a trade still
  open at the train window's end is force-closed there ('end_of_data'),
  because that is all someone standing at test_start could have known. Test
  simulations see df[: test_end).
- COSTS, two tiers: 'padded' = the repo's deliberately pessimistic default
  (0.10% fee + 0.05% slip); 'bybit' = 0.055% taker (Bybit perp) + 0.02% slip.
- CONFIG SPACE: the run_exits.py matrix extended with the fix2.5 stop and a
  min-confidence {0, 4} axis, so the walk-forward can select (or reject) the
  in-sample candidate's own family: 5 stops x {t off, t6} x
  {rr off, 1.5, 2, 3} x {c0, c4} = 80 configs.

Signals are computed ONCE on the full frame and filtered by timestamp per
window. That is legitimate — tests/test_no_lookahead.py proves every signal
is bitwise-identical under truncation at its own bar — and it keeps ATR and
SMC state identical to what a continuous live run would have computed.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import pandas as pd

from quantscore import Signal

from .config import BacktestConfig
from .engine import Trade, simulate
from .metrics import summarize

COST_TIERS: dict[str, dict] = {
    "padded": {"fee_rate": 0.001, "slippage_rate": 0.0005},
    "bybit": {"fee_rate": 0.00055, "slippage_rate": 0.0002},
}

# The in-sample candidate (commit 246cc28), byte-for-byte. Costs are supplied
# per tier; nothing else may vary.
CANDIDATE_KWARGS: dict = {
    "stop_method": "fixed_pct", "fixed_pct": 0.025,
    "min_confidence": 4, "time_stop_bars": 6, "min_rr": 2.0,
}

STOP_VARIANTS = (
    ("fix1.5", {"stop_method": "fixed_pct", "fixed_pct": 0.015}),
    ("fix2.0", {"stop_method": "fixed_pct", "fixed_pct": 0.02}),
    ("fix2.5", {"stop_method": "fixed_pct", "fixed_pct": 0.025}),
    ("atr", {"stop_method": "atr"}),
    ("struct", {"stop_method": "structure"}),
)
TIME_GRID = (None, 6)
RR_GRID = (None, 1.5, 2.0, 3.0)
CONF_GRID = (0, 4)

MIN_TRAIN_TRADES = 10


def build_matrix(**cost_kwargs) -> list[tuple[str, BacktestConfig]]:
    """The 80-config selection space. Ids read 'fix2.5+t6+rr2+c4'."""
    configs = []
    for label, stop_kw in STOP_VARIANTS:
        for n in TIME_GRID:
            for rr in RR_GRID:
                for conf in CONF_GRID:
                    cid = (label + (f"+t{n}" if n else "")
                           + (f"+rr{rr:g}" if rr else "")
                           + (f"+c{conf}" if conf else ""))
                    configs.append((cid, BacktestConfig(
                        time_stop_bars=n, min_rr=rr, min_confidence=conf,
                        **stop_kw, **cost_kwargs)))
    return configs


@dataclass(frozen=True)
class Split:
    train_start: pd.Timestamp
    test_start: pd.Timestamp    # == train end: train is [train_start, test_start)
    test_end: pd.Timestamp      # test is [test_start, test_end)


def make_splits(first_ts: pd.Timestamp, last_ts: pd.Timestamp,
                train_months: int = 12, test_months: int = 3,
                step_months: int = 3) -> list[Split]:
    """Rolling splits anchored at first_ts. Only full test windows count."""
    splits = []
    k = 0
    while True:
        train_start = first_ts + pd.DateOffset(months=step_months * k)
        test_start = train_start + pd.DateOffset(months=train_months)
        test_end = test_start + pd.DateOffset(months=test_months)
        if test_end > last_ts:
            return splits
        splits.append(Split(train_start, test_start, test_end))
        k += 1


def signals_between(signals: list[Signal], start, end) -> list[Signal]:
    return [s for s in signals if start <= s.timestamp < end]


_FLIP = {"long": "short", "short": "long"}


def flip_signals(signals: list[Signal]) -> list[Signal]:
    """Trend-following remap (Test A): the same envelope-cross events with
    direction inverted — a cross ABOVE the upper band becomes a LONG breakout,
    a cross BELOW the lower band a SHORT breakdown. All other fields (bands,
    order block, confidence) are carried unchanged; the confidence score's
    factors are mean-reversion-designed, so Test A never filters on it."""
    return [dataclasses.replace(s, direction=_FLIP.get(s.direction, s.direction))
            for s in signals]


def select_config(df: pd.DataFrame, signals: list[Signal],
                  configs: list[tuple[str, BacktestConfig]], split: Split,
                  min_trades: int = MIN_TRAIN_TRADES,
                  signal_sets: dict[str, list[Signal]] | None = None,
                  ) -> tuple[str, BacktestConfig, dict] | None:
    """Best config on the train window, judged on train data ONLY.

    The frame handed to simulate() ends strictly before test_start, so no
    bar of the test window can influence the choice. Returns None when no
    config produced >= min_trades train trades. `signal_sets` maps a config
    id to its own signal list (e.g. veto-filtered variants); configs not in
    the mapping use `signals`.
    """
    train_df = df[df.index < split.test_start]
    best = None
    for cid, cfg in configs:
        source = signal_sets.get(cid, signals) if signal_sets else signals
        train_signals = signals_between(source, split.train_start,
                                        split.test_start)
        s = summarize(simulate(train_df, train_signals, cfg).trades)
        if s["n"] < min_trades:
            continue
        if best is None or s["expectancy"] > best[2]["expectancy"]:
            best = (cid, cfg, s)
    return best


@dataclass(frozen=True)
class SplitResult:
    split: Split
    config_id: str | None       # None: no config met min_trades — split skipped
    train: dict | None          # train-window summary of the selected config
    test: dict | None           # test-window summary of the same config, frozen
    trades: list[Trade]         # the out-of-sample trades (empty when skipped)


def walk_forward(df: pd.DataFrame, signals: list[Signal],
                 configs: list[tuple[str, BacktestConfig]],
                 splits: list[Split],
                 min_trades: int = MIN_TRAIN_TRADES,
                 signal_sets: dict[str, list[Signal]] | None = None,
                 ) -> list[SplitResult]:
    results = []
    for sp in splits:
        pick = select_config(df, signals, configs, sp, min_trades, signal_sets)
        if pick is None:
            results.append(SplitResult(sp, None, None, None, []))
            continue
        cid, cfg, train_s = pick
        source = signal_sets.get(cid, signals) if signal_sets else signals
        test_df = df[df.index < sp.test_end]
        test_signals = signals_between(source, sp.test_start, sp.test_end)
        res = simulate(test_df, test_signals, cfg)
        results.append(SplitResult(sp, cid, train_s,
                                   summarize(res.trades), res.trades))
    return results


def pooled_oos_trades(results: list[SplitResult]) -> list[Trade]:
    """All out-of-sample trades, chronological. Test windows tile without
    overlap and every trade closes by its window's end, so simple
    concatenation in split order is already time-ordered."""
    return [t for r in results for t in r.trades]
