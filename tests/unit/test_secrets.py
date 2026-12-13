from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from meal_orchestrator import cli
from meal_orchestrator.delivery.discord import DiscordWebhookClient
from meal_orchestrator.domain import DiscordMessage
from meal_orchestrator.secrets import MissingSecretError, get_secret, require_secret

_NAME = "EXAMPLE_API_KEY"


class TestGetSecret:
    def test_reads_lower_cased_file(self, secrets_dir: Path) -> None:
        (secrets_dir / "example_api_key").write_text("from-file", encoding="utf-8")
        assert get_secret(_NAME) == "from-file"

    def test_upper_case_file_is_ignored(
        self, secrets_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (secrets_dir / _NAME).write_text("wrong-file", encoding="utf-8")
        monkeypatch.delenv(_NAME, raising=False)
        assert get_secret(_NAME) is None

    def test_file_wins_over_env(self, secrets_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        (secrets_dir / "example_api_key").write_text("from-file", encoding="utf-8")
        monkeypatch.setenv(_NAME, "from-env")
        assert get_secret(_NAME) == "from-file"

    def test_strips_trailing_newline(self, secrets_dir: Path) -> None:
        (secrets_dir / "example_api_key").write_text("from-file\n", encoding="utf-8")
        assert get_secret(_NAME) == "from-file"

    def test_env_fallback_without_file(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(_NAME, "from-env")
        assert get_secret(_NAME) == "from-env"

    def test_missing_is_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(_NAME, raising=False)
        assert get_secret(_NAME) is None

    def test_empty_file_is_unset_without_env_fallback(
        self, secrets_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (secrets_dir / "example_api_key").write_text("\n", encoding="utf-8")
        monkeypatch.setenv(_NAME, "from-env")
        assert get_secret(_NAME) is None

    def test_empty_env_is_unset(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(_NAME, "")
        assert get_secret(_NAME) is None

    def test_file_value_is_not_copied_into_environment(
        self, secrets_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv(_NAME, raising=False)
        (secrets_dir / "example_api_key").write_text("from-file", encoding="utf-8")
        before = dict(os.environ)
        get_secret(_NAME)
        assert dict(os.environ) == before
        assert "from-file" not in os.environ.values()

    @pytest.mark.skipif(os.geteuid() == 0, reason="root can read any file")
    def test_unreadable_file_raises(
        self, secrets_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = secrets_dir / "example_api_key"
        path.write_text("from-file", encoding="utf-8")
        path.chmod(0)
        monkeypatch.setenv(_NAME, "from-env")
        try:
            with pytest.raises(PermissionError):
                get_secret(_NAME)
        finally:
            path.chmod(0o600)


class TestRequireSecret:
    def test_returns_value(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(_NAME, "from-env")
        assert require_secret(_NAME) == "from-env"

    def test_missing_raises_with_name_only(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(_NAME, raising=False)
        with pytest.raises(MissingSecretError) as excinfo:
            require_secret(_NAME)
        assert _NAME in str(excinfo.value)
        assert isinstance(excinfo.value, KeyError)


class TestCallersReadFiles:
    def test_cli_accepts_openrouter_key_from_file(
        self, secrets_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        (secrets_dir / "openrouter_api_key").write_text("from-file", encoding="utf-8")
        with (
            patch.object(cli, "load_app_config"),
            patch.object(cli, "load_users_config"),
            patch.object(cli, "configure_logging"),
            patch.object(cli, "RunOrchestrator") as orchestrator,
        ):
            orchestrator.return_value.run.return_value = []
            assert cli.main([]) == 0

    def test_cli_exits_without_openrouter_key(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        assert cli.main([]) == 2
        assert "OPENROUTER_API_KEY is required" in capsys.readouterr().err

    def test_discord_reads_configured_webhook_name_from_file(
        self, secrets_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("DISCORD_EXAMPLE_WEBHOOK_URL", raising=False)
        url = "https://discord.com/api/webhooks/123/abc"
        (secrets_dir / "discord_example_webhook_url").write_text(url, encoding="utf-8")
        response = MagicMock()
        response.__enter__.return_value.read.return_value = b""
        with patch("urllib.request.urlopen", return_value=response) as urlopen:
            DiscordWebhookClient().notify(
                DiscordMessage(
                    webhook_env="DISCORD_EXAMPLE_WEBHOOK_URL",
                    title="t",
                    description="d",
                    color=0,
                )
            )
        assert urlopen.call_args.args[0].full_url == url
