"""TelegramDelivery: sends the card via the Telegram Bot API.

Credentials come from the environment (TELEGRAM_BOT_TOKEN /
TELEGRAM_CHAT_ID; a .env file is loaded if present — see .env.example),
NEVER hard-coded. Messages are sent as plain text (no parse_mode: Markdown
escaping is a correctness minefield and the card doesn't need it).

Failures raise DeliveryError. The bot token appears in the request URL, so
error messages are built from status/description only — never the URL.
"""

from __future__ import annotations

import logging
import os

from .base import Delivery, DeliveryError

logger = logging.getLogger("delivery")

_API_URL = "https://api.telegram.org/bot{token}/sendMessage"


class TelegramDelivery(Delivery):
    name = "telegram"

    def __init__(self, token: str | None = None, chat_id: str | None = None,
                 session=None, timeout: float = 10.0, load_env: bool = True):
        if load_env:
            from dotenv import load_dotenv
            load_dotenv()
        self.token = token or os.getenv("TELEGRAM_BOT_TOKEN")
        self.chat_id = chat_id or os.getenv("TELEGRAM_CHAT_ID")
        if not self.token or not self.chat_id:
            raise DeliveryError(
                "telegram credentials missing: set TELEGRAM_BOT_TOKEN and "
                "TELEGRAM_CHAT_ID in the environment or .env (see .env.example)"
            )
        self.timeout = timeout
        self._session = session        # injected in tests; real one built lazily

    def _get_session(self):
        if self._session is None:
            import requests
            self._session = requests.Session()
        return self._session

    def send(self, text: str) -> None:
        url = _API_URL.format(token=self.token)
        payload = {"chat_id": self.chat_id, "text": text,
                   "disable_web_page_preview": True}
        try:
            resp = self._get_session().post(url, json=payload,
                                            timeout=self.timeout)
        except Exception as exc:
            # never include `url` (contains the token) in the error
            raise DeliveryError(
                f"telegram send failed: {type(exc).__name__}: {exc}") from exc

        try:
            body = resp.json()
        except Exception:
            body = {}
        if resp.status_code != 200 or not body.get("ok", False):
            raise DeliveryError(
                "telegram API rejected the message: "
                f"status {resp.status_code}, "
                f"description: {body.get('description', 'n/a')}")
        logger.info("telegram: message delivered to chat %s", self.chat_id)
