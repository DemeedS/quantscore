"""Port of STEM's position-size calculator (Pine line 352 area).

Matches Roman's current source (`indicator (6).txt`, updated 2026-07-06 to
his live code): ``loss_percent = (entry - stop) / entry * 100``. An earlier
stale copy of the file divided by ``(entry_price * 100)`` — a precedence bug
his live indicator never had; his exact on-chart input->output values are
pinned in tests/test_golden_master.py and the formula is guarded by
tests/test_calculator.py::test_live_formula_not_stale_file.

Pine yields ``na`` on division by zero; here that maps to ``float('nan')``,
which propagates through downstream values the same way.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


def _pine_div(a: float, b: float) -> float:
    """Division with Pine semantics: anything / 0 -> na (NaN)."""
    if b == 0 or math.isnan(b) or math.isnan(a):
        return float("nan")
    return a / b


def amount_of_fixation(entry_volume: float, entry_point: float, fixation_level: float) -> float:
    """Pine line 343: (1/entry_point - 1/fixation_level) * entry_volume * fixation_level."""
    return (
        _pine_div(1.0, entry_point) - _pine_div(1.0, fixation_level)
    ) * entry_volume * fixation_level


@dataclass(frozen=True)
class EntryVolumeResult:
    loss_percent: float
    entry_amount: float
    entry_amount_currency: float


def entry_volume_into_transaction(
    deposit_amount: float,
    entry_price: float,
    stop: float,
    risk: float,
    margin_amount: float,
) -> EntryVolumeResult:
    """Live-STEM formulas, evaluated left-to-right as Pine does.

    loss_percent          = (entry_price - stop) / entry_price * 100
    entry_amount          = deposit_amount / loss_percent * risk / margin_amount
    entry_amount_currency = entry_amount / entry_price
    """
    loss_percent = _pine_div(entry_price - stop, entry_price) * 100.0
    entry_amount = _pine_div(
        _pine_div(deposit_amount, loss_percent) * risk, margin_amount
    )
    entry_amount_currency = _pine_div(entry_amount, entry_price)
    return EntryVolumeResult(loss_percent, entry_amount, entry_amount_currency)
