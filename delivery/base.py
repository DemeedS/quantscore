"""Delivery interface: anything that can carry a rendered setup card.

Adapters implement one method — send(text). Failures RAISE DeliveryError
(agreed 2026-07-06): for a trading pipe, a silent delivery failure is the
worst outcome, so the caller always finds out and decides (retry, fall back,
alert). Error messages must never contain credentials.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class DeliveryError(RuntimeError):
    """A message could not be delivered. Never carries secrets."""


class Delivery(ABC):
    name: str = "abstract"

    @abstractmethod
    def send(self, text: str) -> None:
        """Deliver `text`; raise DeliveryError if it could not be delivered."""
