from __future__ import annotations

import json
import traceback
import urllib.error
from unittest.mock import MagicMock, patch

import pytest

from meal_orchestrator.delivery.discord import DiscordWebhookClient, InvalidWebhookUrlError
from meal_orchestrator.domain import DiscordMessage
from meal_orchestrator.retries import RetryError
from meal_orchestrator.secrets import MissingSecretError

_WEBHOOK_ENV = "DISCORD_TEST_WEBHOOK_URL"
_WEBHOOK_URL = "https://discord.com/api/webhooks/123/abc"


def _make_message(mention_user_id: str | None = None) -> DiscordMessage:
    return DiscordMessage(
        webhook_env=_WEBHOOK_ENV,
        run_id="run-1",
        title="Meal plan ready",
        description="Hey <@123>, your meal plan for 2026-07-07–2026-07-11 is ready.",
        color=0x2ECC71,
        mention_user_id=mention_user_id,
    )


def _mock_urlopen():
    mock_resp = MagicMock()
    mock_resp.read.return_value = b""
    mock_resp.__enter__ = lambda s: s
    mock_resp.__exit__ = MagicMock(return_value=False)
    return mock_resp


class TestDiscordWebhookClientNotify:
    def test_sends_without_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(_WEBHOOK_ENV, _WEBHOOK_URL)
        with patch("urllib.request.urlopen", return_value=_mock_urlopen()):
            DiscordWebhookClient().notify(_make_message())

    def test_resolves_url_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(_WEBHOOK_ENV, _WEBHOOK_URL)
        captured = {}

        def side_effect(req, timeout=None):
            captured["url"] = req.full_url
            return _mock_urlopen()

        with patch("urllib.request.urlopen", side_effect=side_effect):
            DiscordWebhookClient().notify(_make_message())

        assert captured["url"] == _WEBHOOK_URL

    def test_sends_embed_in_body(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(_WEBHOOK_ENV, _WEBHOOK_URL)
        captured = {}

        def side_effect(req, timeout=None):
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _mock_urlopen()

        msg = _make_message()
        with (
            patch("urllib.request.urlopen", side_effect=side_effect),
            patch("meal_orchestrator.delivery.discord.__version__", "1.2.3"),
        ):
            DiscordWebhookClient().notify(msg)

        embed = captured["body"]["embeds"][0]
        assert embed["title"] == msg.title
        assert embed["description"] == msg.description
        assert embed["color"] == msg.color
        assert embed["footer"] == {"text": "Meal Orchestrator 1.2.3 | run-1"}

    def test_message_without_mention_is_a_plain_embed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(_WEBHOOK_ENV, _WEBHOOK_URL)
        with patch("urllib.request.urlopen", return_value=_mock_urlopen()) as urlopen:
            DiscordWebhookClient().notify(_make_message())

        assert json.loads(urlopen.call_args.args[0].data).keys() == {"username", "embeds"}

    @pytest.mark.parametrize(
        ("url", "expected_url"),
        [
            (_WEBHOOK_URL, f"{_WEBHOOK_URL}?with_components=true"),
            (f"{_WEBHOOK_URL}?thread_id=1", f"{_WEBHOOK_URL}?thread_id=1&with_components=true"),
        ],
    )
    def test_message_with_mention_is_a_container_notifying_only_that_user(
        self, monkeypatch: pytest.MonkeyPatch, url: str, expected_url: str
    ) -> None:
        monkeypatch.setenv(_WEBHOOK_ENV, url)
        msg = _make_message("123")
        with (
            patch("urllib.request.urlopen", return_value=_mock_urlopen()) as urlopen,
            patch("meal_orchestrator.delivery.discord.__version__", "1.2.3"),
        ):
            DiscordWebhookClient().notify(msg)

        request = urlopen.call_args.args[0]
        assert request.full_url == expected_url
        body = json.loads(request.data)
        # Discord rejects content or embeds next to the Components V2 flag.
        assert body.keys() == {"username", "flags", "allowed_mentions", "components"}
        assert body["flags"] == 32768
        assert body["allowed_mentions"] == {"users": ["123"]}
        [container] = body["components"]
        assert container["type"] == 17
        assert container["accent_color"] == msg.color
        assert {text["type"] for text in container["components"]} == {10}
        title, description, footer = [text["content"] for text in container["components"]]
        assert title == f"**{msg.title}**"
        assert description == msg.description
        assert footer.startswith("-# Meal Orchestrator 1.2.3 | run-1 • <t:")

    def test_raises_when_secret_not_set(self) -> None:
        client = DiscordWebhookClient()
        msg = DiscordMessage(
            webhook_env="MISSING_DISCORD_ENV", run_id="run-1", title="T", description="D", color=0
        )
        with pytest.raises(MissingSecretError):
            client.notify(msg)

    @pytest.mark.parametrize("mention_user_id", [None, "123"])
    @pytest.mark.parametrize(
        "url",
        [
            "discord.com/api/webhooks/123/token",
            "https://127.0.0.1:1/api/web hooks/123/token",
        ],
    )
    def test_malformed_url_error_does_not_quote_the_url(
        self, monkeypatch: pytest.MonkeyPatch, url: str, mention_user_id: str | None
    ) -> None:
        monkeypatch.setenv(_WEBHOOK_ENV, url)

        # urlopen isn't mocked: urllib rejects these URLs before connecting.
        with pytest.raises(InvalidWebhookUrlError, match=_WEBHOOK_ENV) as exc_info:
            DiscordWebhookClient().notify(_make_message(mention_user_id))

        assert "123/token" not in "".join(traceback.format_exception(exc_info.value))

    def test_retries_on_429_and_succeeds(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(_WEBHOOK_ENV, _WEBHOOK_URL)
        http_429 = urllib.error.HTTPError(
            url=_WEBHOOK_URL, code=429, msg="Too Many Requests", hdrs={}, fp=None  # type: ignore[arg-type]
        )
        call_count = 0

        def side_effect(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise http_429
            return _mock_urlopen()

        with patch("urllib.request.urlopen", side_effect=side_effect):
            with patch("time.sleep"):
                DiscordWebhookClient(max_retries=3).notify(_make_message())

        assert call_count == 3

    def test_raises_retry_error_after_exhausted_retries(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(_WEBHOOK_ENV, _WEBHOOK_URL)
        http_500 = urllib.error.HTTPError(
            url=_WEBHOOK_URL, code=500, msg="Server Error", hdrs={}, fp=None  # type: ignore[arg-type]
        )
        with patch("urllib.request.urlopen", side_effect=http_500):
            with patch("time.sleep"):
                with pytest.raises(RetryError):
                    DiscordWebhookClient(max_retries=3).notify(_make_message())

    def test_non_retryable_error_raised_immediately(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(_WEBHOOK_ENV, _WEBHOOK_URL)
        http_403 = urllib.error.HTTPError(
            url=_WEBHOOK_URL, code=403, msg="Forbidden", hdrs={}, fp=None  # type: ignore[arg-type]
        )
        call_count = 0

        def side_effect(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            raise http_403

        with patch("urllib.request.urlopen", side_effect=side_effect):
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                DiscordWebhookClient(max_retries=3).notify(_make_message())

        assert exc_info.value.code == 403
        assert call_count == 1
