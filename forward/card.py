"""Setup card for a forward-test signal (trend-following, frozen config).

The mean-reversion card in delivery/format.py shows band TP and confidence
factors — neither applies to the frozen trend config, so this is its own
small formatter in the same visual style. Pure function; delivery adapters
do the sending.
"""

from __future__ import annotations

_EMOJI = {"long": "\U0001F7E2", "short": "\U0001F534"}
_LABEL_W = 12
_REGIME = {1: "UP (close above 200d SMA)", -1: "DOWN (close below 200d SMA)",
           0: "UNKNOWN"}


def _line(label: str, value: str) -> str:
    return f"{label:<{_LABEL_W}} {value}"


def format_forward_card(row: dict, symbol: str) -> str:
    """Render one signal_row from forward.replay as a card."""
    header = (f"{_EMOJI[row['direction']]} {row['direction'].upper()} — "
              f"{symbol}  [forward test]")
    lines = [
        header, str(row["timestamp"]), "",
        _line("Entry ref", f"{row['entry_ref']:,.2f}  (signal close; "
                           "fill = next 1h open)"),
        _line("Stop", f"{row['stop_indicative']:,.2f}  (2.5% from fill)"),
        _line("Target", "none — exit on stop or opposite aligned signal"),
        _line("Regime", _REGIME[row["regime"]]),
        "",
        "FROZEN FORWARD TEST — paper only. Config immutable; see "
        "forward/frozen.py.",
    ]
    return "\n".join(lines)
