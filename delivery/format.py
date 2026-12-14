"""format_signal: QuantScore Signal -> human-readable setup card (plain text).

Card style agreed 2026-07-06: full audit — every fired factor with its points
and detail line, so the score can be verified from a phone. Two fields come
from the CALLER, not the signal (QuantScore is deliberately symbol-blind and
stop-blind): `symbol`, and an optional `stop` (rendered as an em dash until
the risk layer supplies one).

Pure function, no I/O; adapters in this package do the sending.
"""

from __future__ import annotations

from datetime import timezone

_EMOJI = {"long": "\U0001F7E2", "short": "\U0001F534", "flat": "⚪"}
_LABEL_W = 12


def _fmt_ts(ts) -> str:
    if hasattr(ts, "strftime"):
        if getattr(ts, "tzinfo", None) is not None:
            ts = ts.astimezone(timezone.utc)
        return ts.strftime("%Y-%m-%d %H:%M UTC")
    return str(ts)


def _fmt_price(x) -> str:
    return f"{x:,.2f}"


def _line(label: str, value: str) -> str:
    return f"{label:<{_LABEL_W}} {value}"


def format_signal(signal, symbol: str, stop: float | None = None) -> str:
    """Render one signal as a setup card. Handles long/short/flat."""
    emoji = _EMOJI.get(signal.direction, "⚪")
    header = f"{emoji} {signal.direction.upper()} — {symbol}"
    ts_line = _fmt_ts(signal.timestamp)
    trend = signal.trend_state
    trend_line = f"Trend: swing {trend.swing} / internal {trend.internal}"

    if signal.direction == "flat":
        return "\n".join([
            header, ts_line, "",
            "No setup — envelope not crossed on this bar.", "",
            trend_line,
        ])

    if signal.direction == "long":
        tp_value, tp_note = signal.envelope_upper, "(upper band)"
    else:
        tp_value, tp_note = signal.envelope_lower, "(lower band)"

    lines = [
        header, ts_line, "",
        _line("Entry", _fmt_price(signal.entry)),
        _line("Take-profit", f"{_fmt_price(tp_value)}  {tp_note}"),
        _line("Stop", _fmt_price(stop) if stop is not None else "—"),
        _line("Confidence", f"{signal.confidence_0_10}/10"),
        "",
        "Factors:",
    ]
    if signal.factors_fired:
        lines += [f"  {f.points:+.1f}  {f.name} — {f.detail}"
                  for f in signal.factors_fired]
    else:
        lines.append("  (none fired)")
    lines += ["", trend_line]
    return "\n".join(lines)
