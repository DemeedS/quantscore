"""ConsoleDelivery: prints the card. The fallback when no Telegram token
is configured — useful for local runs and debugging."""

from __future__ import annotations

import sys

from .base import Delivery

_RULE = "─" * 40


class ConsoleDelivery(Delivery):
    name = "console"

    def __init__(self, stream=None):
        self._stream = stream          # None -> resolve sys.stdout at send time

    def send(self, text: str) -> None:
        stream = self._stream if self._stream is not None else sys.stdout
        print(f"{_RULE}\n{text}\n{_RULE}", file=stream)
