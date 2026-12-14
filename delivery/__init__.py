"""Delivery: QuantScore signal -> setup card -> a channel.

    from delivery import format_signal, make_delivery

    card = format_signal(signal, symbol="BTC/USD")
    make_delivery().send(card)

Signal-agnostic transport: formats and sends whatever the brain outputs.
No scheduler or run-loop lives here by design — this is the reusable pipe,
not the thing that turns it on.
"""

from __future__ import annotations

import logging
import os

from .base import Delivery, DeliveryError
from .console import ConsoleDelivery
from .format import format_signal
from .telegram import TelegramDelivery

logger = logging.getLogger("delivery")

__all__ = ["ConsoleDelivery", "Delivery", "DeliveryError", "TelegramDelivery",
           "format_signal", "make_delivery"]


def make_delivery() -> Delivery:
    """Telegram when credentials are configured, console otherwise (loudly)."""
    from dotenv import load_dotenv
    load_dotenv()
    if os.getenv("TELEGRAM_BOT_TOKEN") and os.getenv("TELEGRAM_CHAT_ID"):
        return TelegramDelivery(load_env=False)
    logger.info("delivery: no telegram credentials found, using console "
                "(set TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID to switch)")
    return ConsoleDelivery()
