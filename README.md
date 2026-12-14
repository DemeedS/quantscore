# QuantScore

Python port of the **STEM** TradingView indicator (Pine v5) — signal logic
only, no visualization. This is sub-agent #1 of the BTC trading bot: it turns
an hourly OHLCV DataFrame into scored, auditable trade signals.

STEM fuses two LuxAlgo indicators:

1. **Nadaraya-Watson Envelope** (endpoint / non-repainting version) — the
   *entry trigger*. This is a mean-reversion setup: **long** when close
   crosses **below** the lower band, **short** when it crosses **above** the
   upper band. The opposite band is the take-profit boundary.
2. **Smart Money Concepts** — *context*: swing/internal structure (BOS/CHoCH),
   ATR-filtered order blocks, EQH/EQL, and premium/discount zones derived from
   trailing swing extremes.

On top of the port, this module adds a **0–10 confidence score** per signal
(not in STEM): additive, transparent, config-weighted.

## Usage

```python
import pandas as pd
from quantscore import analyze, latest_signal, QuantScoreConfig

df = ...  # DataFrame with open/high/low/close columns, hourly BTC,
          # ideally a DatetimeIndex; needs >= ~1100 bars (see Warm-up)

result = analyze(df)                # full history
result.frame                        # per-bar bands, direction, score, state
result.signals                      # list[Signal] — one per envelope cross

sig = latest_signal(df)             # for live use: most recent completed bar
sig.direction                       # 'long' | 'short' | 'flat'
sig.entry                           # close of the signal bar
sig.envelope_upper / envelope_lower # TP boundary (opposite band)
sig.nearest_order_block             # OrderBlock(top, btm, bar, direction, kind) | None
sig.trend_state                     # TrendState(swing=..., internal=...)
sig.confidence_0_10                 # int
sig.factors_fired                   # tuple[FactorHit] — the audit trail
```

Everything is pure computation (pandas/numpy in, dataclasses out); execution
adapters and position sizing live in later layers. All parameters live in
`quantscore/config.py` (`EnvelopeConfig`, `SMCConfig`, `ScoreConfig`).

### Warm-up

Pine's na-propagation is preserved: the envelope mean needs 500 bars and the
band half-width another 499, so **the first ~998 bars produce no signals**.
Feed at least ~1100 bars of history.

## What was ported (Pine line references)

| Component | Pine lines | Notes |
|---|---|---|
| `gauss`, endpoint NWE, bands | 366, 382–400 | one-sided gaussian mean, fully causal |
| Envelope cross signals | 457–458 | `crossunder(close, lower)` = long ▲, `crossover(close, upper)` = short ▼, exact Pine cross semantics (previous-bar equality counts) |
| ATR(200) / cumulative mean range | 462–463 | Wilder RMA seeded with SMA; `cum(high-low)/bar_index` |
| Swings (50-bar & 5-bar internal) | 488–499, 688–690 | one-sided confirmation state machine; a swing is confirmed `length` bars after it prints |
| BOS/CHoCH + trend state | 817–921 | `trend` (swing) and `itrend` (internal), each −1/0/+1 |
| Order blocks | 502–526, 931–964 | levels only; volatility-filtered extreme bar in the break interval; mitigation on close through the far edge |
| EQH/EQL | 988–1044 | pivot pairs within `atr * eq_threshold` |
| Trailing extremes / zones | 735–736, 790–791, 1176–1191 | feed the premium/discount location factor |
| Position calculator | 343–360 | matched to **live STEM** (reference file current as of 2026-07-06), see bugs below |

The repainting NWE path (Pine 405–437), FVGs, previous-day/week/month levels,
and all drawing/alerts were intentionally not ported.

The [`smart-money-concepts`](https://github.com/joshyattridge/smart-money-concepts)
pip package was evaluated and **not** used: its swing detection (symmetric
rolling pivots) and OB logic differ from this Pine's one-sided state machine,
so it cannot reproduce STEM's values.

## Bugs found in the original Pine (preserved or handled)

1. **Calculator precedence bug (line 352) — was a stale file, now resolved.**
   An earlier copy of the Pine source divided by `entry_price × 100` (loss
   *fraction ÷ 100*); Roman's live STEM shows the conventional percent:
   `(entry − stop) / entry × 100`. The port follows the live indicator, and
   `indicator (6).txt` was replaced with his current source (2026-07-06;
   verified token-identical to the old file everywhere except this line and
   some blanked label texts). His exact on-chart values are pinned in
   `test_golden_master.py::TestCalculatorGoldenMaster` and the formula in
   `test_calculator.py::test_live_formula_not_stale_file`.
   Division by zero returns `NaN` (Pine `na`).
2. **OB mitigation loop (lines 931–964), intent implemented.** The Pine
   mutates the array while iterating and resolves indices via
   `array.indexof` on the *type value* (first match wins) — undefined behavior
   per Pine's own docs. This port removes each block when close breaks its
   own bottom (bullish) / top (bearish).
3. **Degenerate order blocks, skipped.** When no bar in the interval passes
   the volatility filter, Pine pushes a garbage block (top=0, btm=99999999)
   that self-destructs a bar later. This port skips creating a block.
4. **Confluence filter asymmetry (line 822), preserved.** `open - low` where
   `min(close, open) - low` was likely intended. Off by default
   (`ifilter_confluence=False`); ported as written behind the flag.

Other documented choices: swing order blocks are always computed (Pine only
records them when their display toggle is on — off by default); pivot
high/low tie handling is strictly-greater/less on both sides.

## The confidence score

A signal exists only when the envelope was crossed; the score then measures
SMC confluence. For a **long** (shorts mirror), with default weights:

| Factor | Points | Fires when |
|---|---|---|
| `trend_alignment` | +2 | internal structure bullish or neutral (not opposing) |
| `location` | +2 | close in the discount zone: bottom ⅓ (`zone_fraction`) of the trailing swing range |
| `order_block` | +2 | close at/inside an active bullish OB (internal or swing) |
| `stretch` | 0..+2 | linear in (lower band − close) / ATR(200); full points at ≥ 1 ATR (`stretch_full_score_atr`) |
| `liquidity` | +1 | recent EQL or swing low within 0.5 ATR below entry (`liquidity_max_atr`, `liquidity_lookback`) |
| `structure_shift` | +1 | bullish internal CHoCH within the last 5 bars (`choch_lookback`) |
| `counter_trend` | −2 | swing structure strongly bearish (long against it) |
| `vol_spike` | −1 | ATR(14) > 1.5 × its 100-bar SMA (`vol_atr_window`, `vol_spike_ratio`, `vol_avg_window`) |

`confidence = clamp(round_half_up(sum), 0, 10)`; the maximum positive sum is
exactly 10. Every fired factor is returned in `factors_fired` with its points
and a human-readable detail — any score can be audited by summing the list.
All weights and parameters are in `ScoreConfig`.

Design decisions (agreed during the port): discount/premium = outer thirds of
the trailing range; the +2 alignment reads the **internal** trend while the −2
penalty reads the **swing** trend; both OB kinds count, tagged; stretch is
ATR-normalized. The score is separate from position sizing by design.

## Tests

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

Three independent oracles — never the code's own output:

1. **Golden master** (`test_golden_master.py`, skipped until the CSV exists):
   compares bands and signal bars against a TradingView export of STEM itself.
   To produce it: BTC 1h chart, STEM with defaults **except Repainting
   Smoothing = OFF**, ≥ 2000 bars loaded, "Export chart data…" →
   `tests/data/stem_golden.csv`. The first 998 bars are warm-up and excluded.
2. **Hand-computed component tests**: gaussian weights, a 3-weight endpoint
   value, Wilder ATR, the calculator, and a 13-bar SMC scenario traced on
   paper through the Pine logic (swing confirmations → BOS → CHoCH → OB
   creation/mitigation), plus factor-by-factor score tests.
3. **No-lookahead proof** (`test_no_lookahead.py`): for *every* bar, the
   output computed on data truncated at t is bitwise-identical to the full-run
   output at t, and every signal is identical field-for-field under
   truncation. This is the non-repainting guarantee — never loosen it.

The repo also ships Claude Code hooks (`.claude/settings.json`) that run
pytest after every `.py` edit and block completion while tests fail.

## Files

```
quantscore/
  config.py      all tunables (envelope / SMC / score)
  envelope.py    endpoint NWE, bands, Pine-exact cross detection
  smc.py         ATR, swings, BOS/CHoCH, order blocks, EQH/EQL, trailing extremes
  scoring.py     the additive 0-10 confidence score
  signals.py     orchestrator: DataFrame -> QuantScoreResult / Signal
  calculator.py  verbatim position-size calculator
tests/           unit + integration + golden-master + no-lookahead
```

## Forward test (LIVE — frozen config)

**HARD RULE: `forward/frozen.py` MUST NOT be modified while the forward
test runs. If results disappoint, that is the finding — not a trigger to
tune.** Created 2026-07-31, counting from 2026-08-01 UTC.

The frozen strategy: trend-following envelope crosses (long above the upper
band, short below the lower), hard `pricema` veto (longs only with close
above the 200-day SMA, shorts only below, never in unknown), 2.5% fixed
stop, no target, stop-and-reverse on an opposite aligned signal, Bybit-tier
costs. Success criteria are pre-registered in the same file (judged POOLED
at n>=40: confirm at >= +3%/trade and PF >= 1.5; refute at <= 0% or
PF <= 1.0; early refute at n>=20 if <= -2%/trade).

```
.venv/bin/python run_forward.py           # hourly update (idempotent)
.venv/bin/python run_forward.py summary   # results vs frozen baseline
```

Hourly cron (7 past the hour, after the 1h candle closes):

```
7 * * * * cd /Users/demeed/Desktop/trading/code/pine && .venv/bin/python run_forward.py >> data/forward/cron.log 2>&1
```

Logs are append-only JSONL in `data/forward/` (`signals.jsonl` — every
signal, taken or vetoed with reason; `trades.jsonl` — completed outcomes
from the validated engine via full-history replay). Telegram delivery uses
`TELEGRAM_BOT_TOKEN`/`TELEGRAM_CHAT_ID` from `.env` (see `.env.example`);
without them, cards print to the console.
