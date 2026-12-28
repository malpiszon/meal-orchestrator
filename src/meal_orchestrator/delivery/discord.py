from __future__ import annotations

import http.client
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

# Components V2 (https://docs.discord.com/developers/components/reference).
_FLAG_COMPONENTS_V2 = 1 << 15
_TEXT_DISPLAY = 10
_CONTAINER = 17

_BASE_DELAY = 1.0
_BACKOFF_FACTOR = 2.0


class InvalidWebhookUrlError(ValueError):
    """The webhook URL is malformed. Never quotes it: the URL is a secret."""

    def __init__(self, webhook_env: str) -> None:
        super().__init__(f"the webhook URL in {webhook_env} is malformed")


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
        if message.mention_user_id is None:
            payload = _embed_payload(message)
        else:
            payload = _mention_payload(message, message.mention_user_id)
            # Without it Discord ignores components sent to a plain webhook.
            webhook_url += ("&" if "?" in webhook_url else "?") + "with_components=true"
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
        }

        def _call() -> None:
            try:
                post_json(
                    webhook_url, headers=headers, body=body, timeout_seconds=self._timeout_seconds
                )
            except (ValueError, http.client.InvalidURL):
                # `from None`: these errors quote the URL, which holds the webhook's
                # token, and a chained cause would put it into logged tracebacks.
                raise InvalidWebhookUrlError(message.webhook_env) from None

        with_retries(
            _call,
            max_attempts=self._max_retries,
            base_delay_seconds=_BASE_DELAY,
            backoff_factor=_BACKOFF_FACTOR,
            retryable=is_transient_http_error,
            operation_name=f"discord webhook env={message.webhook_env}",
        )
        logger.info("discord notification sent: webhook_env=%s", message.webhook_env)


def _embed_payload(message: DiscordMessage) -> dict:
    return {
        "username": APP_NAME,
        "embeds": [
            {
                "title": message.title,
                "description": message.description,
                "color": message.color,
                "footer": {"text": _footer(message)},
                "timestamp": datetime.now(UTC).isoformat(),
            }
        ],
    }


def _mention_payload(message: DiscordMessage, user_id: str) -> dict:
    """An embed lookalike made of components: a mention in an embed doesn't notify the user."""
    sent_at = int(datetime.now(UTC).timestamp())
    texts = [
        f"**{message.title}**",
        message.description,
        f"-# {_footer(message)} • <t:{sent_at}:f>",
    ]
    return {
        "username": APP_NAME,
        "flags": _FLAG_COMPONENTS_V2,
        "allowed_mentions": {"users": [user_id]},
        "components": [
            {
                "type": _CONTAINER,
                "accent_color": message.color,
                "components": [{"type": _TEXT_DISPLAY, "content": text} for text in texts],
            }
        ],
    }


def _footer(message: DiscordMessage) -> str:
    return f"{APP_NAME} {__version__} | {message.run_id}"
