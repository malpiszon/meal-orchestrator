from __future__ import annotations

import json
import logging
from datetime import UTC, datetime

from meal_orchestrator import APP_NAME, USER_AGENT, __version__
from meal_orchestrator.domain import DiscordMessage
from meal_orchestrator.http import post_json
from meal_orchestrator.retries import is_transient_http_error, with_retries
from meal_orchestrator.secrets import require_secret

logger = logging.getLogger(__name__)

COLOR_SUCCESS = 0x2ECC71
COLOR_INFO = 0x3498DB
COLOR_WARNING = 0xF39C12
COLOR_ERROR = 0xE74C3C

_BASE_DELAY = 1.0
_BACKOFF_FACTOR = 2.0


class DiscordWebhookClient:
    def __init__(
        self,
        *,
        max_retries: int = 3,
        timeout_seconds: int = 10,
    ) -> None:
        self._max_retries = max_retries
        self._timeout_seconds = timeout_seconds

    def notify(self, message: DiscordMessage) -> None:
        webhook_url = require_secret(message.webhook_env)
        payload = {
            "username": APP_NAME,
            "embeds": [
                {
                    "title": message.title,
                    "description": message.description,
                    "color": message.color,
                    "footer": {"text": f"{APP_NAME} {__version__} | {message.run_id}"},
                    "timestamp": datetime.now(UTC).isoformat(),
                }
            ],
        }
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
        }

        def _call() -> None:
            post_json(
                webhook_url, headers=headers, body=body, timeout_seconds=self._timeout_seconds
            )

        with_retries(
            _call,
            max_attempts=self._max_retries,
            base_delay_seconds=_BASE_DELAY,
            backoff_factor=_BACKOFF_FACTOR,
            retryable=is_transient_http_error,
            operation_name=f"discord webhook env={message.webhook_env}",
        )
        logger.info("discord notification sent: webhook_env=%s", message.webhook_env)
