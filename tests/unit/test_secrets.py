from __future__ import annotations

import os
from dataclasses import replace
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from meal_orchestrator import cli
from meal_orchestrator.config.models import MoWebDeliveryConfig
from meal_orchestrator.delivery.discord import DiscordWebhookClient
from meal_orchestrator.domain import DiscordMessage
from meal_orchestrator.domain.models import RunContext
from meal_orchestrator.ops_notifications import ops_webhook_env
from meal_orchestrator.orchestrator import RunOrchestrator
from meal_orchestrator.secrets import (
    InvalidSecretError,
    MissingSecretError,
    UnreadableSecretError,
    get_secret,
    require_secret,
)
from meal_orchestrator.workflow import _discord_disabled_reason
from tests.unit import helpers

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

    def test_unreadable_file_warns_and_is_unset_without_env_fallback(
        self, secrets_dir: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        (secrets_dir / "example_api_key").mkdir()
        monkeypatch.setenv(_NAME, "from-env")
        assert get_secret(_NAME) is None
        assert "example_api_key" in caplog.text
        assert "IsADirectoryError" in caplog.text
        assert "from-env" not in caplog.text

    def test_undecodable_file_warns_without_leaking_content(
        self, secrets_dir: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        (secrets_dir / "example_api_key").write_bytes(b"ab\xffcd")
        assert get_secret(_NAME) is None
        assert "UnicodeDecodeError" in caplog.text
        assert "0xff" not in caplog.text

    def test_unreadable_error_does_not_chain_the_cause(self, secrets_dir: Path) -> None:
        (secrets_dir / "example_api_key").write_bytes(b"ab\xffcd")
        with pytest.raises(UnreadableSecretError) as excinfo:
            require_secret(_NAME)
        assert excinfo.value.__cause__ is None
        assert excinfo.value.__suppress_context__

    @pytest.mark.parametrize("value", ["sk-SENTINEL\nrest", "sk-SENTINEL\rrest", "a\x00b"])
    def test_control_character_in_file_is_rejected_without_the_value(
        self, secrets_dir: Path, caplog: pytest.LogCaptureFixture, value: str
    ) -> None:
        (secrets_dir / "example_api_key").write_text(value, encoding="utf-8")
        with pytest.raises(InvalidSecretError) as excinfo:
            require_secret(_NAME)
        assert "SENTINEL" not in str(excinfo.value)
        assert get_secret(_NAME) is None
        assert "control character" in caplog.text
        assert "SENTINEL" not in caplog.text

    def test_control_character_in_env_is_rejected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(_NAME, "sk-SENTINEL\nrest")
        with pytest.raises(InvalidSecretError, match="from the environment"):
            require_secret(_NAME)

    def test_unreadable_secrets_dir_does_not_fall_back_to_env(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        not_a_dir = tmp_path / "not-a-dir"
        not_a_dir.write_text("x", encoding="utf-8")
        monkeypatch.setenv("MEAL_ORCHESTRATOR_SECRETS_DIR", str(not_a_dir))
        monkeypatch.setenv(_NAME, "from-env")
        assert get_secret(_NAME) is None

    def test_empty_secrets_dir_env_means_default_not_cwd(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "example_api_key").write_text("from-cwd", encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("MEAL_ORCHESTRATOR_SECRETS_DIR", "")
        monkeypatch.setenv(_NAME, "from-env")
        assert get_secret(_NAME) == "from-env"

    @pytest.mark.parametrize("name", ["../../etc/hostname", "a/b", "", "A-B", "a.b"])
    def test_rejects_names_outside_the_pattern(self, name: str) -> None:
        with pytest.raises(ValueError, match="invalid secret name"):
            get_secret(name)


class TestRequireSecret:
    def test_returns_value(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(_NAME, "from-env")
        assert require_secret(_NAME) == "from-env"

    def test_missing_raises_with_name_only(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(_NAME, raising=False)
        with pytest.raises(MissingSecretError) as excinfo:
            require_secret(_NAME)
        assert _NAME in str(excinfo.value)

    def test_unreadable_file_raises_with_path(self, secrets_dir: Path) -> None:
        (secrets_dir / "example_api_key").mkdir()
        with pytest.raises(UnreadableSecretError, match="example_api_key.*IsADirectoryError"):
            require_secret(_NAME)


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

    def test_cli_exits_on_unreadable_openrouter_key(
        self, secrets_dir: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        (secrets_dir / "openrouter_api_key").mkdir()
        assert cli.main([]) == 2
        assert "cannot read" in capsys.readouterr().err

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
                    run_id="run-1",
                    title="t",
                    description="d",
                    color=0,
                )
            )
        assert urlopen.call_args.args[0].full_url == url


class TestBestEffortFeaturesSurviveUnreadableFiles:
    """Optional features switch off on an unreadable secret file instead of failing the run."""

    def test_ops_notifications_off(self, secrets_dir: Path) -> None:
        (secrets_dir / "discord_ops_webhook_url").mkdir()
        assert ops_webhook_env(helpers.app_config()) is None

    def test_user_discord_off(self, secrets_dir: Path) -> None:
        (secrets_dir / "discord_user_webhook_url").mkdir()
        context = RunContext(
            run_id="r",
            week_start=date(2026, 7, 6),
            week_end=date(2026, 7, 10),
            dry_run=False,
            provider_id="example_provider",
        )
        assert _discord_disabled_reason(context, helpers.user_config()) == "secret not set"

    def test_mo_web_off(self, secrets_dir: Path, tmp_path: Path) -> None:
        (secrets_dir / "mo_web_token").mkdir()
        config = helpers.app_config()
        config = replace(
            config,
            delivery=replace(
                config.delivery,
                mo_web=MoWebDeliveryConfig(
                    url="https://example.com/ingest", token_env="MO_WEB_TOKEN"
                ),
            ),
        )
        orchestrator = RunOrchestrator(app_config=config, users=[], project_root=tmp_path)
        assert orchestrator._build_mo_web_client("r") is None
