from __future__ import annotations

import json
import urllib.error
from dataclasses import replace
from datetime import date, datetime

from meal_orchestrator.batch_coordinator import BatchCoordinator
from meal_orchestrator.batch_runner import (
    PendingBatchState,
    PendingBatchUser,
    load_state,
    save_state,
)
from meal_orchestrator.config import AppConfig
from meal_orchestrator.config.models import BatchConfig
from meal_orchestrator.delivery.discord import COLOR_INFO, COLOR_WARNING
from meal_orchestrator.domain import LlmResult, ProviderMenuRequest, ProviderResult, WorkflowStatus
from meal_orchestrator.orchestrator import RunOptions, RunOrchestrator
from meal_orchestrator.providers import ProviderAdapter
from tests.unit.helpers import (
    FakeDiscordClient,
    FakeEmailClient,
    app_config,
    assert_run_id_only_in_field,
    canonical_menu,
    week_assessment,
)


def _user(tmp_path, user_id: str):
    from tests.unit.helpers import user_config

    prompt_file = tmp_path / f"{user_id}.md"
    prompt_file.write_text(f"Choose meals for {user_id}.", encoding="utf-8")
    return replace(
        user_config(prompt_file.relative_to(tmp_path)),
        id=user_id,
        email=f"{user_id}@example.com",
    )


class RecordingProvider(ProviderAdapter):
    provider_id = "example_provider"

    def get_canonical_week_menu(self, request: ProviderMenuRequest):
        return ProviderResult(menu=canonical_menu())


def _no_capability_check(model: str, **_kwargs) -> None:
    pass


def _batch_app_config(tmp_path, **batch_kwargs) -> AppConfig:
    # 0 so `poll_until_terminal`'s pre-first-check delay/backoff (real
    # time.sleep, not injectable through the orchestrator) doesn't actually
    # slow tests down.
    batch_kwargs.setdefault("initial_check_delay_seconds", 0)
    batch_kwargs.setdefault("initial_poll_interval_seconds", 0)
    return app_config(
        batch=BatchConfig(enabled=True, state_dir=tmp_path / "batch_state", **batch_kwargs)
    )


def test_batch_state_persists_through_delivery_not_cleared_before_it(tmp_path, monkeypatch) -> None:
    """The pending-batch state file must stay in place until delivery is
    actually finished, not right after polling reports COMPLETED — otherwise
    a crash during delivery (email/Discord for many users) loses the ability
    to resume, forcing a full duplicate (billable) batch resubmission.
    """
    users = [_user(tmp_path, "alan")]
    state_path = tmp_path / "batch_state" / "pending_batch.json"
    captured_custom_ids: list[str] = []

    def capturing_submit_batch(rows, **_kwargs):
        captured_custom_ids.extend(row.custom_id for row in rows)
        return "batch-1"

    def fake_get_batch(batch_id, **_kwargs):
        return {
            "status": "completed",
            "results": [
                {
                    "custom_id": custom_id,
                    "response": {
                        "status_code": 200,
                        "body": {
                            "model": "test-model",
                            "choices": [
                                {
                                    "message": {
                                        "content": week_assessment(
                                            canonical_menu()
                                        ).model_dump_json()
                                    }
                                }
                            ],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 20},
                        },
                    },
                    "error": None,
                }
                for custom_id in captured_custom_ids
            ],
        }

    monkeypatch.setattr("meal_orchestrator.batch_coordinator.submit_batch", capturing_submit_batch)
    monkeypatch.setattr("meal_orchestrator.batch_coordinator.get_batch", fake_get_batch)

    state_existed_during_delivery = []
    original_deliver = BatchCoordinator._deliver

    def spy_deliver(self, *args, **kwargs):
        state_existed_during_delivery.append(state_path.exists())
        return original_deliver(self, *args, **kwargs)

    monkeypatch.setattr(BatchCoordinator, "_deliver", spy_deliver)

    class UnusedLlmClient:
        def generate(self, request, **_kwargs):
            raise AssertionError("synchronous LLM client must not be used when batch succeeds")

    orchestrator = RunOrchestrator(
        app_config=_batch_app_config(tmp_path),
        users=users,
        project_root=tmp_path,
        provider_factory=lambda provider_id: RecordingProvider(),
        llm_client=UnusedLlmClient(),
        email_client=FakeEmailClient(),
        discord_client=FakeDiscordClient(),
        capability_check=_no_capability_check,
    )

    results = orchestrator.run(RunOptions(week_start=date(2026, 6, 1), dry_run=False))

    assert results[0].status == WorkflowStatus.COMPLETED
    assert state_existed_during_delivery == [True]
    assert not state_path.exists()


def test_batch_mode_submits_polls_and_delivers(tmp_path, monkeypatch) -> None:
    users = [_user(tmp_path, "alan"), _user(tmp_path, "bob")]
    submitted_rows = []

    def fake_submit_batch(rows, **_kwargs):
        submitted_rows.extend(rows)
        return "batch-1"

    def fake_get_batch(batch_id, **_kwargs):
        return {
            "status": "completed",
            "results": [
                {
                    "custom_id": row.custom_id,
                    "response": {
                        "status_code": 200,
                        "body": {
                            "model": row.model,
                            "choices": [
                                {
                                    "message": {
                                        "content": week_assessment(
                                            row.payload.menu
                                        ).model_dump_json()
                                    }
                                }
                            ],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 20},
                        },
                    },
                    "error": None,
                }
                for row in submitted_rows
            ],
        }

    monkeypatch.setattr("meal_orchestrator.batch_coordinator.submit_batch", fake_submit_batch)
    monkeypatch.setattr("meal_orchestrator.batch_coordinator.get_batch", fake_get_batch)

    class UnusedLlmClient:
        def generate(self, request, **_kwargs):
            raise AssertionError("synchronous LLM client must not be used when batch succeeds")

    email_client = FakeEmailClient()
    orchestrator = RunOrchestrator(
        app_config=_batch_app_config(tmp_path),
        users=users,
        project_root=tmp_path,
        provider_factory=lambda provider_id: RecordingProvider(),
        llm_client=UnusedLlmClient(),
        email_client=email_client,
        discord_client=FakeDiscordClient(),
        capability_check=_no_capability_check,
    )

    results = orchestrator.run(RunOptions(week_start=date(2026, 6, 1), dry_run=False))

    assert all(r.status == WorkflowStatus.COMPLETED for r in results)
    assert len(email_client.messages) == 2
    assert not (tmp_path / "batch_state" / "pending_batch.json").exists()
    assert not (tmp_path / "batch_state" / "run.lock").exists()


def test_batch_mode_saves_raw_batch_result_as_artifact_not_just_a_log_line(
    tmp_path, monkeypatch
) -> None:
    """The raw OpenRouter batch response (aggregate cost/usage, request
    counts, every row's full LLM output) must be durably saved — logging it
    on every poll would dump an arbitrarily large payload to stdout, so it's
    only ever written to a dedicated artifact file, once per run.
    """
    from meal_orchestrator.config.models import ArtifactConfig

    users = [_user(tmp_path, "alan")]
    submitted_rows = []

    def fake_submit_batch(rows, **_kwargs):
        submitted_rows.extend(rows)
        return "batch-1"

    def fake_get_batch(batch_id, **_kwargs):
        return {
            "status": "completed",
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "cost": 0.001234},
            "results": [
                {
                    "custom_id": row.custom_id,
                    "response": {
                        "status_code": 200,
                        "body": {
                            "model": row.model,
                            "choices": [
                                {
                                    "message": {
                                        "content": week_assessment(
                                            row.payload.menu
                                        ).model_dump_json()
                                    }
                                }
                            ],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 20},
                        },
                    },
                    "error": None,
                }
                for row in submitted_rows
            ],
        }

    monkeypatch.setattr("meal_orchestrator.batch_coordinator.submit_batch", fake_submit_batch)
    monkeypatch.setattr("meal_orchestrator.batch_coordinator.get_batch", fake_get_batch)

    class UnusedLlmClient:
        def generate(self, request, **_kwargs):
            raise AssertionError("synchronous LLM client must not be used when batch succeeds")

    orchestrator = RunOrchestrator(
        app_config=app_config(
            batch=BatchConfig(
                enabled=True,
                state_dir=tmp_path / "batch_state",
                initial_check_delay_seconds=0,
                initial_poll_interval_seconds=0,
            ),
            artifacts=ArtifactConfig(
                path=tmp_path / "artifacts", retention_days=14, max_runs=10
            ),
        ),
        users=users,
        project_root=tmp_path,
        provider_factory=lambda provider_id: RecordingProvider(),
        llm_client=UnusedLlmClient(),
        email_client=FakeEmailClient(),
        discord_client=FakeDiscordClient(),
        capability_check=_no_capability_check,
    )

    results = orchestrator.run(RunOptions(week_start=date(2026, 6, 1), dry_run=False))

    assert results[0].status == WorkflowStatus.COMPLETED
    run_dirs = [
        d for d in (tmp_path / "artifacts").iterdir() if d.is_dir()
    ]
    assert len(run_dirs) == 1  # one directory per run
    saved = json.loads((run_dirs[0] / "batch_result.json").read_text())
    assert saved["usage"]["cost"] == 0.001234
    assert saved["results"][0]["custom_id"].endswith(":alan")

    run_metadata = json.loads((run_dirs[0] / "metadata.json").read_text())
    assert run_metadata["mode"] == "batch"
    assert run_metadata["aggregate_usage"]["cost"] == 0.001234


def test_batch_mode_status_check_log_is_small_not_the_full_response(
    tmp_path, monkeypatch, caplog
) -> None:
    """The per-check status log must stay a small, fixed-size line — the
    full response (potentially every row's complete LLM output) belongs
    only in the batch-result artifact, not in every poll's log record.
    """
    import logging

    users = [_user(tmp_path, "alan")]
    submitted_rows = []
    huge_content = week_assessment(canonical_menu()).model_dump_json()

    def fake_submit_batch(rows, **_kwargs):
        submitted_rows.extend(rows)
        return "batch-1"

    def fake_get_batch(batch_id, **_kwargs):
        return {
            "status": "completed",
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "cost": 0.001234},
            "request_counts": {"total": 1, "completed": 1, "failed": 0},
            "results": [
                {
                    "custom_id": row.custom_id,
                    "response": {
                        "status_code": 200,
                        "body": {
                            "model": row.model,
                            "choices": [{"message": {"content": huge_content}}],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 20},
                        },
                    },
                    "error": None,
                }
                for row in submitted_rows
            ],
        }

    monkeypatch.setattr("meal_orchestrator.batch_coordinator.submit_batch", fake_submit_batch)
    monkeypatch.setattr("meal_orchestrator.batch_coordinator.get_batch", fake_get_batch)

    class UnusedLlmClient:
        def generate(self, request, **_kwargs):
            raise AssertionError("synchronous LLM client must not be used when batch succeeds")

    orchestrator = RunOrchestrator(
        app_config=_batch_app_config(tmp_path),
        users=users,
        project_root=tmp_path,
        provider_factory=lambda provider_id: RecordingProvider(),
        llm_client=UnusedLlmClient(),
        email_client=FakeEmailClient(),
        discord_client=FakeDiscordClient(),
        capability_check=_no_capability_check,
    )

    with caplog.at_level(logging.INFO):
        results = orchestrator.run(RunOptions(week_start=date(2026, 6, 1), dry_run=False))

    assert results[0].status == WorkflowStatus.COMPLETED
    check_logs = [r for r in caplog.records if "batch status check" in r.message]
    assert len(check_logs) == 1
    assert check_logs[0].status == "completed"
    assert check_logs[0].request_counts == {"total": 1, "completed": 1, "failed": 0}
    assert not hasattr(check_logs[0], "batch_data")
    assert huge_content not in check_logs[0].getMessage()


def test_batch_mode_retries_row_failures_synchronously_with_fallback_models(
    tmp_path, monkeypatch
) -> None:
    """A failed/missing batch row must get the same resilience a sync-mode call
    would — retried synchronously, including trying configured fallback_models —
    rather than being marked permanently FAILED with no second chance.
    """
    users = [_user(tmp_path, "alan"), _user(tmp_path, "bob")]

    def fake_submit_batch(rows, **_kwargs):
        return "batch-1"

    def fake_get_batch(batch_id, **_kwargs):
        return {"status": "completed", "results": []}  # every row missing -> per-row error

    monkeypatch.setattr("meal_orchestrator.batch_coordinator.submit_batch", fake_submit_batch)
    monkeypatch.setattr("meal_orchestrator.batch_coordinator.get_batch", fake_get_batch)

    class FallbackOnlyLlmClient:
        """Only succeeds when called with the configured fallback model — proves
        the synchronous retry path (which tries fallback_models) is actually
        used for a batch row failure, not a bare permanent-FAILED synthesis."""

        def generate(self, request, **_kwargs):
            candidates = [request.model, *request.fallback_models]
            if "fallback-model" not in candidates:
                raise AssertionError("fallback_models were dropped for the batch retry path")
            return LlmResult(
                structured=week_assessment(request.payload.menu),
                model="fallback-model",
                attempt=2,
            )

    monkeypatch.setenv("DISCORD_OPS_WEBHOOK_URL", "https://example.com/ops")
    email_client = FakeEmailClient()
    discord = FakeDiscordClient()
    orchestrator = RunOrchestrator(
        app_config=app_config(
            fallback_models=["fallback-model"],
            batch=BatchConfig(
                enabled=True,
                state_dir=tmp_path / "batch_state",
                initial_check_delay_seconds=0,
                initial_poll_interval_seconds=0,
            ),
        ),
        users=users,
        project_root=tmp_path,
        provider_factory=lambda provider_id: RecordingProvider(),
        llm_client=FallbackOnlyLlmClient(),
        email_client=email_client,
        discord_client=discord,
        capability_check=_no_capability_check,
    )

    results = orchestrator.run(RunOptions(week_start=date(2026, 6, 1), dry_run=False))

    assert all(r.status == WorkflowStatus.COMPLETED for r in results)
    assert all(r.model == "fallback-model" for r in results)
    assert len(email_client.messages) == 2
    # Both rows needed synchronous retry — a systemic-looking failure — so a
    # single aggregate ops alert must fire alongside the per-user ones, not
    # just N individual "completed" notifications with no pattern visible.
    summary_msg = next(
        m for m in discord.messages if "batch rows required synchronous fallback" in m.description
    )
    assert "2/2" in summary_msg.description
    assert "alan" in summary_msg.description
    assert "bob" in summary_msg.description
    # Both rows fell back to synchronous retry, so there's no batch-delivered
    # cohort left to summarize — each user already got a real-time per-user
    # notification (like plain sync mode), and that's the only one they get.
    assert not any(m.title == "Batch run summary" for m in discord.messages)


def test_batch_mode_single_row_failure_still_sends_aggregate_alert(tmp_path, monkeypatch) -> None:
    """Even a single failed row (not just a mass/systemic failure) gets the
    summary alert — it's cheap to send and there's no safe threshold below
    which a paid-for batch row silently needing a full-price retry should
    stay invisible at the aggregate level.
    """
    users = [_user(tmp_path, "alan"), _user(tmp_path, "bob")]
    monkeypatch.setenv("DISCORD_OPS_WEBHOOK_URL", "https://example.com/ops")

    submitted_ids: list[str] = []

    def capturing_submit_batch(rows, **_kwargs):
        submitted_ids.extend(row.custom_id for row in rows)
        return "batch-1"

    def fake_get_batch(batch_id, **_kwargs):
        # Only alan's row comes back completed — bob's is simply absent from
        # the results, which parse_batch_results reports as "missing_from_batch".
        completed_ids = [row_id for row_id in submitted_ids if "alan" in row_id]
        return {
            "status": "completed",
            "results": [
                {
                    "custom_id": row_id,
                    "response": {
                        "status_code": 200,
                        "body": {
                            "model": "test-model",
                            "choices": [
                                {
                                    "message": {
                                        "content": week_assessment(
                                            canonical_menu()
                                        ).model_dump_json()
                                    }
                                }
                            ],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 20},
                        },
                    },
                    "error": None,
                }
                for row_id in completed_ids
            ],
        }

    monkeypatch.setattr("meal_orchestrator.batch_coordinator.submit_batch", capturing_submit_batch)
    monkeypatch.setattr("meal_orchestrator.batch_coordinator.get_batch", fake_get_batch)

    class SyncFallbackLlmClient:
        def generate(self, request, **_kwargs):
            return LlmResult(
                structured=week_assessment(request.payload.menu), model=request.model, attempt=1
            )

    discord = FakeDiscordClient()
    orchestrator = RunOrchestrator(
        app_config=_batch_app_config(tmp_path),
        users=users,
        project_root=tmp_path,
        provider_factory=lambda provider_id: RecordingProvider(),
        llm_client=SyncFallbackLlmClient(),
        email_client=FakeEmailClient(),
        discord_client=discord,
        capability_check=_no_capability_check,
    )

    results = orchestrator.run(RunOptions(week_start=date(2026, 6, 1), dry_run=False))

    assert all(r.status == WorkflowStatus.COMPLETED for r in results)
    summary_msg = next(
        m for m in discord.messages if "batch rows required synchronous fallback" in m.description
    )
    assert "1/2" in summary_msg.description
    assert "bob" in summary_msg.description
    # alan's row was actually delivered from the batch, so it's the only one
    # counted in the batch summary — bob fell back to synchronous retry and
    # already got a real-time per-user notification instead (asserted above).
    batch_summary_msg = next(m for m in discord.messages if m.title == "Batch run summary")
    assert "1 completed" in batch_summary_msg.description
    assert "bob" not in batch_summary_msg.description


def test_batch_mode_no_aggregate_alert_when_every_row_succeeds(tmp_path, monkeypatch) -> None:
    users = [_user(tmp_path, "alan")]
    monkeypatch.setenv("DISCORD_OPS_WEBHOOK_URL", "https://example.com/ops")
    submitted_ids: list[str] = []

    def capturing_submit_batch(rows, **_kwargs):
        submitted_ids.extend(row.custom_id for row in rows)
        return "batch-1"

    def fake_get_batch(batch_id, **_kwargs):
        return {
            "status": "completed",
            "results": [
                {
                    "custom_id": custom_id,
                    "response": {
                        "status_code": 200,
                        "body": {
                            "model": "test-model",
                            "choices": [
                                {
                                    "message": {
                                        "content": week_assessment(
                                            canonical_menu()
                                        ).model_dump_json()
                                    }
                                }
                            ],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 20},
                        },
                    },
                    "error": None,
                }
                for custom_id in submitted_ids
            ],
        }

    monkeypatch.setattr("meal_orchestrator.batch_coordinator.submit_batch", capturing_submit_batch)
    monkeypatch.setattr("meal_orchestrator.batch_coordinator.get_batch", fake_get_batch)

    class UnusedLlmClient:
        def generate(self, request, **_kwargs):
            raise AssertionError("synchronous LLM client must not be used when batch succeeds")

    discord = FakeDiscordClient()
    orchestrator = RunOrchestrator(
        app_config=_batch_app_config(tmp_path),
        users=users,
        project_root=tmp_path,
        provider_factory=lambda provider_id: RecordingProvider(),
        llm_client=UnusedLlmClient(),
        email_client=FakeEmailClient(),
        discord_client=discord,
        capability_check=_no_capability_check,
    )

    results = orchestrator.run(RunOptions(week_start=date(2026, 6, 1), dry_run=False))

    assert all(r.status == WorkflowStatus.COMPLETED for r in results)
    assert not any(
        "batch rows required synchronous fallback" in m.description for m in discord.messages
    )
    summary_msg = next(m for m in discord.messages if m.title == "Batch run summary")
    assert "1 completed" in summary_msg.description
    assert "0 failed" in summary_msg.description


def test_batch_summary_includes_aggregate_cost_tokens_and_time(tmp_path, monkeypatch) -> None:
    users = [_user(tmp_path, "alan")]
    monkeypatch.setenv("DISCORD_OPS_WEBHOOK_URL", "https://example.com/ops")
    submitted_ids: list[str] = []

    def capturing_submit_batch(rows, **_kwargs):
        submitted_ids.extend(row.custom_id for row in rows)
        return "batch-1"

    def fake_get_batch(batch_id, **_kwargs):
        return {
            "status": "completed",
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "cost": 0.0012},
            "results": [
                {
                    "custom_id": custom_id,
                    "response": {
                        "status_code": 200,
                        "body": {
                            "model": "test-model",
                            "choices": [
                                {
                                    "message": {
                                        "content": week_assessment(
                                            canonical_menu()
                                        ).model_dump_json()
                                    }
                                }
                            ],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 20},
                        },
                    },
                    "error": None,
                }
                for custom_id in submitted_ids
            ],
        }

    monkeypatch.setattr("meal_orchestrator.batch_coordinator.submit_batch", capturing_submit_batch)
    monkeypatch.setattr("meal_orchestrator.batch_coordinator.get_batch", fake_get_batch)

    class UnusedLlmClient:
        def generate(self, request, **_kwargs):
            raise AssertionError("synchronous LLM client must not be used when batch succeeds")

    discord = FakeDiscordClient()
    orchestrator = RunOrchestrator(
        app_config=_batch_app_config(tmp_path),
        users=users,
        project_root=tmp_path,
        provider_factory=lambda provider_id: RecordingProvider(),
        llm_client=UnusedLlmClient(),
        email_client=FakeEmailClient(),
        discord_client=discord,
        capability_check=_no_capability_check,
    )

    results = orchestrator.run(RunOptions(week_start=date(2026, 6, 1), dry_run=False))

    assert all(r.status == WorkflowStatus.COMPLETED for r in results)
    summary_msg = next(m for m in discord.messages if m.title == "Batch run summary")
    assert "Total cost: $0.001200" in summary_msg.description
    assert "total tokens: 10 in / 20 out" in summary_msg.description
    assert "total time:" in summary_msg.description
    submitted_msg = next(m for m in discord.messages if m.title == "Batch submitted")
    assert "batch-1" in submitted_msg.description
    assert "1 user(s)" in submitted_msg.description
    assert submitted_msg.color == COLOR_INFO
    assert_run_id_only_in_field(discord.messages)
    assert discord.messages.index(submitted_msg) < discord.messages.index(summary_msg)


def test_batch_summary_cost_combines_aggregate_with_fallback_rows(tmp_path, monkeypatch) -> None:
    """A row that fell back to synchronous retry isn't part of OpenRouter's
    batch-level aggregate usage — its real cost must still be added on top,
    not silently dropped from the batch summary's total.
    """
    users = [_user(tmp_path, "alan"), _user(tmp_path, "bob")]
    monkeypatch.setenv("DISCORD_OPS_WEBHOOK_URL", "https://example.com/ops")
    submitted_ids: list[str] = []

    def capturing_submit_batch(rows, **_kwargs):
        submitted_ids.extend(row.custom_id for row in rows)
        return "batch-1"

    def fake_get_batch(batch_id, **_kwargs):
        # Only alan's row comes back completed — bob's falls back to sync.
        completed_ids = [row_id for row_id in submitted_ids if "alan" in row_id]
        return {
            "status": "completed",
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "cost": 0.0012},
            "results": [
                {
                    "custom_id": row_id,
                    "response": {
                        "status_code": 200,
                        "body": {
                            "model": "test-model",
                            "choices": [
                                {
                                    "message": {
                                        "content": week_assessment(
                                            canonical_menu()
                                        ).model_dump_json()
                                    }
                                }
                            ],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 20},
                        },
                    },
                    "error": None,
                }
                for row_id in completed_ids
            ],
        }

    monkeypatch.setattr("meal_orchestrator.batch_coordinator.submit_batch", capturing_submit_batch)
    monkeypatch.setattr("meal_orchestrator.batch_coordinator.get_batch", fake_get_batch)

    class UsageTrackingSyncFallbackLlmClient:
        def generate(self, request, on_attempt=None, **_kwargs):
            if on_attempt is not None:
                on_attempt(
                    1,
                    None,
                    {
                        "model": request.model,
                        "usage": {"cost": 0.0005, "prompt_tokens": 15, "completion_tokens": 25},
                    },
                    {"model": request.model},
                )
            return LlmResult(
                structured=week_assessment(request.payload.menu), model=request.model, attempt=1
            )

    discord = FakeDiscordClient()
    orchestrator = RunOrchestrator(
        app_config=_batch_app_config(tmp_path),
        users=users,
        project_root=tmp_path,
        provider_factory=lambda provider_id: RecordingProvider(),
        llm_client=UsageTrackingSyncFallbackLlmClient(),
        email_client=FakeEmailClient(),
        discord_client=discord,
        capability_check=_no_capability_check,
    )

    results = orchestrator.run(RunOptions(week_start=date(2026, 6, 1), dry_run=False))

    assert all(r.status == WorkflowStatus.COMPLETED for r in results)
    summary_msg = next(m for m in discord.messages if m.title == "Batch run summary")
    # 0.0012 (batch aggregate, covers alan only) + 0.0005 (bob's real sync-fallback cost).
    assert "Total cost: $0.001700" in summary_msg.description
    assert "total tokens: 25 in / 45 out" in summary_msg.description


def test_batch_mode_pages_immediately_on_failure_but_summarizes_successes(
    tmp_path, monkeypatch
) -> None:
    """Both rows are actually delivered from the batch (no missing/errored
    rows, so nothing falls back) — bob's delivery fails at the email step.
    bob's failure must still page immediately per-user (unchanged urgency),
    while alan's success is folded into the one summary message instead of
    getting its own near-simultaneous ping.
    """
    users = [_user(tmp_path, "alan"), _user(tmp_path, "bob")]
    monkeypatch.setenv("DISCORD_OPS_WEBHOOK_URL", "https://example.com/ops")
    submitted_ids: list[str] = []

    def capturing_submit_batch(rows, **_kwargs):
        submitted_ids.extend(row.custom_id for row in rows)
        return "batch-1"

    def fake_get_batch(batch_id, **_kwargs):
        return {
            "status": "completed",
            "results": [
                {
                    "custom_id": custom_id,
                    "response": {
                        "status_code": 200,
                        "body": {
                            "model": "test-model",
                            "choices": [
                                {
                                    "message": {
                                        "content": week_assessment(
                                            canonical_menu()
                                        ).model_dump_json()
                                    }
                                }
                            ],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 20},
                        },
                    },
                    "error": None,
                }
                for custom_id in submitted_ids
            ],
        }

    monkeypatch.setattr("meal_orchestrator.batch_coordinator.submit_batch", capturing_submit_batch)
    monkeypatch.setattr("meal_orchestrator.batch_coordinator.get_batch", fake_get_batch)

    class UnusedLlmClient:
        def generate(self, request, **_kwargs):
            raise AssertionError("synchronous LLM client must not be used when batch succeeds")

    class SelectiveFailEmailClient:
        def send(self, message, idempotency_key: str) -> None:
            if message.to.startswith("bob"):
                raise RuntimeError("smtp down")

    discord = FakeDiscordClient()
    orchestrator = RunOrchestrator(
        app_config=_batch_app_config(tmp_path),
        users=users,
        project_root=tmp_path,
        provider_factory=lambda provider_id: RecordingProvider(),
        llm_client=UnusedLlmClient(),
        email_client=SelectiveFailEmailClient(),
        discord_client=discord,
        capability_check=_no_capability_check,
    )

    results = orchestrator.run(RunOptions(week_start=date(2026, 6, 1), dry_run=False))

    assert {r.status for r in results} == {WorkflowStatus.COMPLETED, WorkflowStatus.FAILED}

    failed_result = next(r for r in results if r.status == WorkflowStatus.FAILED)
    # bob's row was already delivered from the batch (with real token counts) before
    # failing at the email step — that data must survive into the FAILED result, not
    # be dropped just because llm_attempts_summary (a sync-only mechanism) is unset.
    assert failed_result.prompt_tokens == 10
    assert failed_result.completion_tokens == 20

    failed_msg = next(m for m in discord.messages if m.title == "Workflow failed")
    assert "bob" in failed_msg.description
    assert "tokens: 10 in / 20 out" in failed_msg.description

    summary_msg = next(m for m in discord.messages if m.title == "Batch run summary")
    assert "1 completed" in summary_msg.description
    assert "1 failed" in summary_msg.description
    assert "bob" in summary_msg.description


def test_batch_mode_falls_back_to_sync_when_batch_times_out(tmp_path, monkeypatch) -> None:
    users = [_user(tmp_path, "alan")]

    def fake_submit_batch(rows, **_kwargs):
        return "batch-1"

    monkeypatch.setattr("meal_orchestrator.batch_coordinator.submit_batch", fake_submit_batch)
    monkeypatch.setattr(
        "meal_orchestrator.batch_coordinator.poll_until_terminal", lambda *a, **k: None
    )

    class SyncFallbackLlmClient:
        def generate(self, request, **_kwargs):
            return LlmResult(
                structured=week_assessment(request.payload.menu), model=request.model, attempt=1
            )

    monkeypatch.setenv("DISCORD_OPS_WEBHOOK_URL", "https://example.com/ops")
    discord = FakeDiscordClient()

    orchestrator = RunOrchestrator(
        app_config=_batch_app_config(tmp_path),
        users=users,
        project_root=tmp_path,
        provider_factory=lambda provider_id: RecordingProvider(),
        llm_client=SyncFallbackLlmClient(),
        email_client=FakeEmailClient(),
        discord_client=discord,
        capability_check=_no_capability_check,
    )

    results = orchestrator.run(RunOptions(week_start=date(2026, 6, 1), dry_run=False))

    assert results[0].status == WorkflowStatus.COMPLETED
    assert not (tmp_path / "batch_state" / "pending_batch.json").exists()
    fallback_msg = next(
        m for m in discord.messages if "Falling back to synchronous" in m.description
    )
    assert fallback_msg.color == COLOR_WARNING
    assert_run_id_only_in_field(discord.messages)


def test_batch_failure_reason_reaches_ops_alert_and_metadata(tmp_path, monkeypatch) -> None:
    from meal_orchestrator.config.models import ArtifactConfig

    monkeypatch.setattr(
        "meal_orchestrator.batch_coordinator.submit_batch", lambda rows, **_kwargs: "batch-1"
    )
    monkeypatch.setattr(
        "meal_orchestrator.batch_coordinator.poll_until_terminal",
        lambda *a, **k: {"status": "failed", "error": {"message": "Unsupported field."}},
    )

    class SyncFallbackLlmClient:
        def generate(self, request, **_kwargs):
            return LlmResult(
                structured=week_assessment(request.payload.menu), model=request.model, attempt=1
            )

    monkeypatch.setenv("DISCORD_OPS_WEBHOOK_URL", "https://example.com/ops")
    discord = FakeDiscordClient()
    orchestrator = RunOrchestrator(
        app_config=replace(
            _batch_app_config(tmp_path),
            artifacts=ArtifactConfig(path=tmp_path / "artifacts", retention_days=14, max_runs=10),
        ),
        users=[_user(tmp_path, "example")],
        project_root=tmp_path,
        provider_factory=lambda provider_id: RecordingProvider(),
        llm_client=SyncFallbackLlmClient(),
        email_client=FakeEmailClient(),
        discord_client=discord,
        capability_check=_no_capability_check,
    )

    results = orchestrator.run(RunOptions(week_start=date(2026, 6, 1), dry_run=False))

    assert results[0].status == WorkflowStatus.COMPLETED
    assert any(
        m.description.endswith("batch batch-1 ended as failed: Unsupported field.")
        for m in discord.messages
    )
    (metadata_path,) = (tmp_path / "artifacts").glob("*/metadata.json")
    metadata = json.loads(metadata_path.read_text())
    assert metadata["fallback_reason"] == "batch batch-1 ended as failed: Unsupported field."


def test_batch_resume_deadline_counts_from_original_submission_not_resume_time(
    tmp_path, monkeypatch
) -> None:
    """max_wait_hours must bound total wait from the batch's original submission,
    not reset to a fresh window every time a crashed process resumes polling —
    otherwise a batch that keeps crashing right before completing could poll
    forever, well past the configured cap.
    """
    from datetime import UTC, datetime, timedelta

    long_expired_submission = (datetime.now(UTC) - timedelta(hours=5)).isoformat()
    save_state(
        tmp_path / "batch_state",
        PendingBatchState(
            run_id="run-resume",
            batch_id="batch-existing",
            submitted_at=long_expired_submission,
            week_start="2026-06-01",
            week_end="2026-06-05",
            model="test-model",
            users=[PendingBatchUser(user_id="alan", custom_id="run-resume:alan")],
        ),
    )

    get_batch_calls = []

    def fake_get_batch(batch_id, **_kwargs):
        get_batch_calls.append(batch_id)
        return {"status": "in_progress"}  # still pending, forever

    monkeypatch.setattr("meal_orchestrator.batch_coordinator.get_batch", fake_get_batch)

    class SyncFallbackLlmClient:
        def generate(self, request, **_kwargs):
            return LlmResult(
                structured=week_assessment(request.payload.menu), model=request.model, attempt=1
            )

    orchestrator = RunOrchestrator(
        app_config=_batch_app_config(tmp_path, max_wait_hours=1),
        users=[_user(tmp_path, "alan")],
        project_root=tmp_path,
        provider_factory=lambda provider_id: RecordingProvider(),
        llm_client=SyncFallbackLlmClient(),
        email_client=FakeEmailClient(),
        discord_client=FakeDiscordClient(),
        capability_check=_no_capability_check,
    )

    results = orchestrator.run(RunOptions(week_start=date(2026, 6, 1), dry_run=False))

    # Submission was already 5h old against a 1h cap, so the deadline must be
    # treated as already passed — a single status check, then immediate
    # fallback to sync — not a fresh 1h wait counted from "now".
    assert len(get_batch_calls) == 1
    assert results[0].status == WorkflowStatus.COMPLETED


def test_batch_mode_resumes_pending_state_instead_of_resubmitting(tmp_path, monkeypatch) -> None:
    users = [_user(tmp_path, "alan")]
    save_state(
        tmp_path / "batch_state",
        PendingBatchState(
            run_id="run-resume",
            batch_id="batch-existing",
            submitted_at="2026-06-01T00:00:00+00:00",
            week_start="2026-06-01",
            week_end="2026-06-05",
            model="test-model",
            users=[PendingBatchUser(user_id="alan", custom_id="run-resume:alan")],
        ),
    )

    submit_calls = []
    monkeypatch.setattr(
        "meal_orchestrator.batch_coordinator.submit_batch",
        lambda rows, **k: submit_calls.append(rows) or "should-not-be-called",
    )

    def fake_get_batch(batch_id, **_kwargs):
        assert batch_id == "batch-existing"
        return {
            "status": "completed",
            "results": [
                {
                    "custom_id": "run-resume:alan",
                    "response": {
                        "status_code": 200,
                        "body": {
                            "model": "test-model",
                            "choices": [
                                {
                                    "message": {
                                        "content": week_assessment(
                                            canonical_menu()
                                        ).model_dump_json()
                                    }
                                }
                            ],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 20},
                        },
                    },
                    "error": None,
                }
            ],
        }

    monkeypatch.setattr("meal_orchestrator.batch_coordinator.get_batch", fake_get_batch)

    class UnusedLlmClient:
        def generate(self, request, **_kwargs):
            raise AssertionError("synchronous LLM client must not be used on batch resume")

    email_client = FakeEmailClient()
    orchestrator = RunOrchestrator(
        app_config=_batch_app_config(tmp_path),
        users=users,
        project_root=tmp_path,
        provider_factory=lambda provider_id: RecordingProvider(),
        llm_client=UnusedLlmClient(),
        email_client=email_client,
        discord_client=FakeDiscordClient(),
        capability_check=_no_capability_check,
    )

    results = orchestrator.run(RunOptions(week_start=date(2026, 6, 1), dry_run=False))

    assert submit_calls == []
    assert results[0].status == WorkflowStatus.COMPLETED
    assert len(email_client.messages) == 1
    assert not (tmp_path / "batch_state" / "pending_batch.json").exists()


def test_batch_resume_saves_raw_batch_result_as_artifact(tmp_path, monkeypatch) -> None:
    """The artifact_store=... wiring added to submit_and_process must also
    reach the resume path — resume() calls the same _await_and_deliver, so a
    resumed batch's raw response should be saved exactly like a fresh one.
    """
    from meal_orchestrator.config.models import ArtifactConfig

    users = [_user(tmp_path, "alan")]
    save_state(
        tmp_path / "batch_state",
        PendingBatchState(
            run_id="run-resume",
            batch_id="batch-existing",
            submitted_at="2026-06-01T00:00:00+00:00",
            week_start="2026-06-01",
            week_end="2026-06-05",
            model="test-model",
            users=[PendingBatchUser(user_id="alan", custom_id="run-resume:alan")],
        ),
    )

    monkeypatch.setattr(
        "meal_orchestrator.batch_coordinator.submit_batch",
        lambda rows, **k: "should-not-be-called",
    )

    def fake_get_batch(batch_id, **_kwargs):
        return {
            "status": "completed",
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "cost": 0.000567},
            "results": [
                {
                    "custom_id": "run-resume:alan",
                    "response": {
                        "status_code": 200,
                        "body": {
                            "model": "test-model",
                            "choices": [
                                {
                                    "message": {
                                        "content": week_assessment(
                                            canonical_menu()
                                        ).model_dump_json()
                                    }
                                }
                            ],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 20},
                        },
                    },
                    "error": None,
                }
            ],
        }

    monkeypatch.setattr("meal_orchestrator.batch_coordinator.get_batch", fake_get_batch)

    class UnusedLlmClient:
        def generate(self, request, **_kwargs):
            raise AssertionError("synchronous LLM client must not be used on batch resume")

    orchestrator = RunOrchestrator(
        app_config=app_config(
            batch=BatchConfig(enabled=True, state_dir=tmp_path / "batch_state"),
            artifacts=ArtifactConfig(
                path=tmp_path / "artifacts", retention_days=14, max_runs=10
            ),
        ),
        users=users,
        project_root=tmp_path,
        provider_factory=lambda provider_id: RecordingProvider(),
        llm_client=UnusedLlmClient(),
        email_client=FakeEmailClient(),
        discord_client=FakeDiscordClient(),
        capability_check=_no_capability_check,
    )

    results = orchestrator.run(RunOptions(week_start=date(2026, 6, 1), dry_run=False))

    assert results[0].status == WorkflowStatus.COMPLETED
    saved = json.loads(
        (tmp_path / "artifacts" / "run-resume" / "batch_result.json").read_text()
    )
    assert saved["usage"]["cost"] == 0.000567
    run_metadata = json.loads(
        (tmp_path / "artifacts" / "run-resume" / "metadata.json").read_text()
    )
    assert run_metadata["aggregate_usage"]["cost"] == 0.000567


def test_batch_resume_warns_when_a_pending_user_was_removed_from_config(
    tmp_path, monkeypatch, caplog
) -> None:
    """A user present in the saved batch state but no longer in the current
    user config must not be silently dropped — their share of the batch was
    already submitted and billed, so losing it needs to be visible in logs.
    """
    import logging

    users = [_user(tmp_path, "alan")]  # "bob" was removed from config
    save_state(
        tmp_path / "batch_state",
        PendingBatchState(
            run_id="run-resume",
            batch_id="batch-existing",
            submitted_at="2026-06-01T00:00:00+00:00",
            week_start="2026-06-01",
            week_end="2026-06-05",
            model="test-model",
            users=[
                PendingBatchUser(user_id="alan", custom_id="run-resume:alan"),
                PendingBatchUser(user_id="bob", custom_id="run-resume:bob"),
            ],
        ),
    )

    monkeypatch.setattr(
        "meal_orchestrator.batch_coordinator.submit_batch", lambda rows, **k: "should-not-be-called"
    )

    def fake_get_batch(batch_id, **_kwargs):
        return {
            "status": "completed",
            "results": [
                {
                    "custom_id": "run-resume:alan",
                    "response": {
                        "status_code": 200,
                        "body": {
                            "model": "test-model",
                            "choices": [
                                {
                                    "message": {
                                        "content": week_assessment(
                                            canonical_menu()
                                        ).model_dump_json()
                                    }
                                }
                            ],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 20},
                        },
                    },
                    "error": None,
                }
            ],
        }

    monkeypatch.setattr("meal_orchestrator.batch_coordinator.get_batch", fake_get_batch)

    class UnusedLlmClient:
        def generate(self, request, **_kwargs):
            raise AssertionError("synchronous LLM client must not be used on batch resume")

    orchestrator = RunOrchestrator(
        app_config=_batch_app_config(tmp_path),
        users=users,
        project_root=tmp_path,
        provider_factory=lambda provider_id: RecordingProvider(),
        llm_client=UnusedLlmClient(),
        email_client=FakeEmailClient(),
        discord_client=FakeDiscordClient(),
        capability_check=_no_capability_check,
    )

    with caplog.at_level(logging.WARNING):
        results = orchestrator.run(RunOptions(week_start=date(2026, 6, 1), dry_run=False))

    assert results[0].status == WorkflowStatus.COMPLETED
    assert any(
        "bob" in record.message and "no longer in the user config" in record.message
        for record in caplog.records
    )


def test_batch_mode_skipped_for_dry_run(tmp_path, monkeypatch) -> None:
    users = [_user(tmp_path, "alan")]

    def fail_if_called(*args, **kwargs):
        raise AssertionError("batch client must not be used for dry runs")

    monkeypatch.setattr("meal_orchestrator.batch_coordinator.submit_batch", fail_if_called)

    class SyncLlmClient:
        def generate(self, request, **_kwargs):
            return LlmResult(
                structured=week_assessment(request.payload.menu), model=request.model, attempt=1
            )

    orchestrator = RunOrchestrator(
        app_config=_batch_app_config(tmp_path),
        users=users,
        project_root=tmp_path,
        provider_factory=lambda provider_id: RecordingProvider(),
        llm_client=SyncLlmClient(),
        email_client=FakeEmailClient(),
        discord_client=FakeDiscordClient(),
        capability_check=_no_capability_check,
    )

    results = orchestrator.run(RunOptions(week_start=date(2026, 6, 1), dry_run=True))

    assert results[0].status == WorkflowStatus.COMPLETED


def test_batch_submission_falls_back_to_sync_when_lock_already_held(tmp_path, monkeypatch) -> None:
    from meal_orchestrator.batch_runner import acquire_lock

    monkeypatch.setenv("DISCORD_OPS_WEBHOOK_URL", "https://example.com/ops")
    users = [_user(tmp_path, "alan")]
    assert acquire_lock(tmp_path / "batch_state") is True  # simulate another invocation running

    class SyncLlmClient:
        def generate(self, request, **_kwargs):
            return LlmResult(
                structured=week_assessment(request.payload.menu), model=request.model, attempt=1
            )

    discord = FakeDiscordClient()
    orchestrator = RunOrchestrator(
        app_config=_batch_app_config(tmp_path),
        users=users,
        project_root=tmp_path,
        provider_factory=lambda provider_id: RecordingProvider(),
        llm_client=SyncLlmClient(),
        email_client=FakeEmailClient(),
        discord_client=discord,
        capability_check=_no_capability_check,
    )

    results = orchestrator.run(RunOptions(week_start=date(2026, 6, 1), dry_run=False))

    assert results[0].status == WorkflowStatus.COMPLETED
    # The submit-side lock-busy fallback must alert ops the same way the
    # timeout/failure fallback does — silently falling back to full-price
    # synchronous calls with only a log line would go unnoticed.
    fallback_msg = next(
        m for m in discord.messages if "Falling back to synchronous" in m.description
    )
    assert "run lock already held" in fallback_msg.description


def test_batch_submission_lock_busy_fallback_records_true_started_at(tmp_path) -> None:
    """The lock-busy fallback's run metadata must record when synchronous
    processing actually started, not the moment it finished — otherwise
    metadata.json shows a near-zero duration instead of the real one.
    """
    import time

    from meal_orchestrator.batch_runner import acquire_lock
    from meal_orchestrator.config.models import ArtifactConfig

    users = [_user(tmp_path, "alan")]
    assert acquire_lock(tmp_path / "batch_state") is True  # simulate another invocation running

    class SlowSyncLlmClient:
        def generate(self, request, **_kwargs):
            time.sleep(0.05)
            return LlmResult(
                structured=week_assessment(request.payload.menu), model=request.model, attempt=1
            )

    orchestrator = RunOrchestrator(
        app_config=app_config(
            batch=BatchConfig(enabled=True, state_dir=tmp_path / "batch_state"),
            artifacts=ArtifactConfig(path=tmp_path / "artifacts", retention_days=14, max_runs=10),
        ),
        users=users,
        project_root=tmp_path,
        provider_factory=lambda provider_id: RecordingProvider(),
        llm_client=SlowSyncLlmClient(),
        email_client=FakeEmailClient(),
        discord_client=FakeDiscordClient(),
        capability_check=_no_capability_check,
    )

    results = orchestrator.run(RunOptions(week_start=date(2026, 6, 1), dry_run=False))

    assert results[0].status == WorkflowStatus.COMPLETED
    run_dirs = [d for d in (tmp_path / "artifacts").iterdir() if d.is_dir()]
    assert len(run_dirs) == 1
    metadata = json.loads((run_dirs[0] / "metadata.json").read_text())
    assert metadata["mode"] == "sync_fallback"
    started_at = datetime.fromisoformat(metadata["started_at"])
    ended_at = datetime.fromisoformat(metadata["ended_at"])
    assert (ended_at - started_at).total_seconds() >= 0.05


def test_batch_submission_writes_run_metadata_when_no_users_are_pending(tmp_path) -> None:
    """If every selected user fails during menu fetch, submit_and_process
    never gets a pending user to submit for batch processing — but a
    run-level metadata.json should still be written, matching the invariant
    that a run's metadata.json always exists once batch mode has touched it.
    """
    from meal_orchestrator.config.models import ArtifactConfig
    from meal_orchestrator.providers import MenuUnavailableError

    class MenuUnavailableProvider(ProviderAdapter):
        provider_id = "example_provider"

        def get_canonical_week_menu(self, request: ProviderMenuRequest):
            raise MenuUnavailableError("menu not published yet")

    class UnusedLlmClient:
        def generate(self, request, **_kwargs):
            raise AssertionError("no user should reach the LLM step")

    users = [_user(tmp_path, "alan")]
    orchestrator = RunOrchestrator(
        app_config=app_config(
            batch=BatchConfig(enabled=True, state_dir=tmp_path / "batch_state"),
            artifacts=ArtifactConfig(path=tmp_path / "artifacts", retention_days=14, max_runs=10),
        ),
        users=users,
        project_root=tmp_path,
        provider_factory=lambda provider_id: MenuUnavailableProvider(),
        llm_client=UnusedLlmClient(),
        email_client=FakeEmailClient(),
        discord_client=FakeDiscordClient(),
        capability_check=_no_capability_check,
    )

    results = orchestrator.run(RunOptions(week_start=date(2026, 6, 1), dry_run=False))

    assert results[0].status == WorkflowStatus.MENU_UNAVAILABLE
    run_dirs = [d for d in (tmp_path / "artifacts").iterdir() if d.is_dir()]
    assert len(run_dirs) == 1
    metadata = json.loads((run_dirs[0] / "metadata.json").read_text())
    assert metadata["mode"] == "empty"
    assert metadata["users"] == []


def test_batch_resume_reports_failure_not_empty_success_when_lock_held(tmp_path) -> None:
    """A resume that can't acquire the lock must surface as a FAILED result
    (and a non-zero-looking outcome), not an empty list that a caller like
    cli.py's `any(status == FAILED for r in results)` would read as success.
    """
    from meal_orchestrator.batch_runner import acquire_lock

    save_state(
        tmp_path / "batch_state",
        PendingBatchState(
            run_id="run-locked",
            batch_id="batch-locked",
            submitted_at="2026-06-01T00:00:00+00:00",
            week_start="2026-06-01",
            week_end="2026-06-05",
            model="test-model",
            users=[PendingBatchUser(user_id="alan", custom_id="run-locked:alan")],
        ),
    )
    assert acquire_lock(tmp_path / "batch_state") is True  # simulate another invocation running

    class UnusedLlmClient:
        def generate(self, request, **_kwargs):
            raise AssertionError("must not process anything while locked")

    orchestrator = RunOrchestrator(
        app_config=_batch_app_config(tmp_path),
        users=[_user(tmp_path, "alan")],
        project_root=tmp_path,
        provider_factory=lambda provider_id: RecordingProvider(),
        llm_client=UnusedLlmClient(),
        email_client=FakeEmailClient(),
        discord_client=FakeDiscordClient(),
        capability_check=_no_capability_check,
    )

    results = orchestrator.run(RunOptions(week_start=date(2026, 6, 1), dry_run=False))

    assert len(results) == 1
    assert results[0].status == WorkflowStatus.FAILED
    assert "lock" in results[0].detail
    assert any(r.status == WorkflowStatus.FAILED for r in results)


def test_batch_submission_degrades_to_sync_when_state_dir_unwritable(tmp_path) -> None:
    """If llm.batch.state_dir can't be created (e.g. read-only/unmounted), the
    run must fall back to synchronous processing instead of crashing outright.
    """
    users = [_user(tmp_path, "alan")]
    # Create a plain file where the state directory would go, so mkdir(parents=True)
    # fails with OSError (FileExistsError) instead of succeeding.
    (tmp_path / "batch_state").write_text("not a directory", encoding="utf-8")

    class SyncLlmClient:
        def generate(self, request, **_kwargs):
            return LlmResult(
                structured=week_assessment(request.payload.menu), model=request.model, attempt=1
            )

    orchestrator = RunOrchestrator(
        app_config=_batch_app_config(tmp_path),
        users=users,
        project_root=tmp_path,
        provider_factory=lambda provider_id: RecordingProvider(),
        llm_client=SyncLlmClient(),
        email_client=FakeEmailClient(),
        discord_client=FakeDiscordClient(),
        capability_check=_no_capability_check,
    )

    results = orchestrator.run(RunOptions(week_start=date(2026, 6, 1), dry_run=False))

    assert results[0].status == WorkflowStatus.COMPLETED


def test_batch_submit_failure_falls_back_to_synchronous_and_notifies_ops(
    tmp_path, monkeypatch
) -> None:
    """A rejected batch submission (e.g. HTTP 400 "model has no :batch endpoint")
    must not crash the run — users are processed synchronously and ops is alerted.
    """
    users = [_user(tmp_path, "example")]

    def failing_submit_batch(rows, **_kwargs):
        raise RuntimeError("HTTP Error 400: Model 'x' does not have a :batch endpoint.")

    monkeypatch.setattr("meal_orchestrator.batch_coordinator.submit_batch", failing_submit_batch)
    monkeypatch.setenv("DISCORD_OPS_WEBHOOK_URL", "https://example.com/ops")

    class SyncLlmClient:
        def generate(self, request, **_kwargs):
            return LlmResult(
                structured=week_assessment(request.payload.menu), model=request.model, attempt=1
            )

    email_client = FakeEmailClient()
    discord = FakeDiscordClient()
    orchestrator = RunOrchestrator(
        app_config=_batch_app_config(tmp_path),
        users=users,
        project_root=tmp_path,
        provider_factory=lambda provider_id: RecordingProvider(),
        llm_client=SyncLlmClient(),
        email_client=email_client,
        discord_client=discord,
        capability_check=_no_capability_check,
    )

    results = orchestrator.run(RunOptions(week_start=date(2026, 6, 1), dry_run=False))

    assert all(r.status == WorkflowStatus.COMPLETED for r in results)
    assert len(email_client.messages) == 1
    assert any(":batch endpoint" in m.description for m in discord.messages)
    assert not (tmp_path / "batch_state" / "run.lock").exists()


def _rejecting(model_ids, submitted):
    def fake_submit_batch(rows, **_kwargs):
        model = rows[0].model
        if model in model_ids:
            raise urllib.error.HTTPError(
                "https://openrouter.ai/api/beta/batches",
                400,
                f"Model '{model}' does not have a :batch endpoint.",
                None,
                None,
            )
        submitted.extend(rows)
        return "batch-1"

    return fake_submit_batch


def test_batch_submit_tries_fallback_models_before_going_synchronous(
    tmp_path, monkeypatch
) -> None:
    users = [_user(tmp_path, "example")]
    submitted: list = []
    saved_states: list = []
    monkeypatch.setattr(
        "meal_orchestrator.batch_coordinator.submit_batch",
        _rejecting({"test-model"}, submitted),
    )

    def fake_get_batch(batch_id, **_kwargs):
        saved_states.append(load_state(tmp_path / "batch_state"))
        return {
            "status": "completed",
            "results": [
                {
                    "custom_id": row.custom_id,
                    "response": {
                        "status_code": 200,
                        "body": {
                            "model": row.model,
                            "choices": [
                                {
                                    "message": {
                                        "content": week_assessment(
                                            row.payload.menu
                                        ).model_dump_json()
                                    }
                                }
                            ],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 20},
                        },
                    },
                    "error": None,
                }
                for row in submitted
            ],
        }

    monkeypatch.setattr("meal_orchestrator.batch_coordinator.get_batch", fake_get_batch)

    class UnusedLlmClient:
        def generate(self, request, **_kwargs):
            raise AssertionError("synchronous LLM client must not be used when batch succeeds")

    config = _batch_app_config(tmp_path)
    config = replace(config, llm=replace(config.llm, fallback_models=["model-b", "model-c"]))
    orchestrator = RunOrchestrator(
        app_config=config,
        users=users,
        project_root=tmp_path,
        provider_factory=lambda provider_id: RecordingProvider(),
        llm_client=UnusedLlmClient(),
        email_client=FakeEmailClient(),
        discord_client=FakeDiscordClient(),
        capability_check=_no_capability_check,
    )

    results = orchestrator.run(RunOptions(week_start=date(2026, 6, 1), dry_run=False))

    assert results[0].status == WorkflowStatus.COMPLETED
    assert [row.model for row in submitted] == ["model-b"]
    assert saved_states[0].model == "model-b"
    assert saved_states[0].primary_model == "test-model"


def test_batch_resume_retries_start_from_primary_model_not_accepted_fallback(
    tmp_path, monkeypatch
) -> None:
    """A resumed batch submitted with a fallback model must retry failed rows
    synchronously from the run's primary model, as a non-resumed run does, and
    ops notifications must compare against that primary model too."""
    users = [_user(tmp_path, "example")]
    monkeypatch.setenv("DISCORD_OPS_WEBHOOK_URL", "https://example.com/ops")
    save_state(
        tmp_path / "batch_state",
        PendingBatchState(
            run_id="run-resume",
            batch_id="batch-existing",
            submitted_at="2026-06-01T00:00:00+00:00",
            week_start="2026-06-01",
            week_end="2026-06-05",
            model="model-b",
            users=[PendingBatchUser(user_id="example", custom_id="run-resume:example")],
            primary_model="test-model",
        ),
    )
    monkeypatch.setattr(
        "meal_orchestrator.batch_coordinator.get_batch",
        lambda batch_id, **_kwargs: {"status": "completed", "results": []},
    )
    sync_models: list = []

    class RecordingLlmClient:
        def generate(self, request, **_kwargs):
            sync_models.append([request.model, *request.fallback_models])
            return LlmResult(
                structured=week_assessment(request.payload.menu), model=request.model, attempt=1
            )

    config = _batch_app_config(tmp_path)
    config = replace(config, llm=replace(config.llm, fallback_models=["model-b"]))
    discord = FakeDiscordClient()
    orchestrator = RunOrchestrator(
        app_config=config,
        users=users,
        project_root=tmp_path,
        provider_factory=lambda provider_id: RecordingProvider(),
        llm_client=RecordingLlmClient(),
        email_client=FakeEmailClient(),
        discord_client=discord,
        capability_check=_no_capability_check,
    )

    results = orchestrator.run(RunOptions(week_start=date(2026, 6, 1), dry_run=False))

    assert results[0].status == WorkflowStatus.COMPLETED
    assert sync_models == [["test-model", "model-b"]]
    assert discord.messages
    assert not any("Served by fallback" in m.description for m in discord.messages)


def test_batch_submit_falls_back_to_sync_when_every_model_is_rejected(
    tmp_path, monkeypatch
) -> None:
    users = [_user(tmp_path, "example")]
    monkeypatch.setattr(
        "meal_orchestrator.batch_coordinator.submit_batch",
        _rejecting({"test-model", "model-b"}, []),
    )
    monkeypatch.setenv("DISCORD_OPS_WEBHOOK_URL", "https://example.com/ops")

    class SyncLlmClient:
        def generate(self, request, **_kwargs):
            return LlmResult(
                structured=week_assessment(request.payload.menu), model=request.model, attempt=1
            )

    config = _batch_app_config(tmp_path)
    config = replace(config, llm=replace(config.llm, fallback_models=["model-b"]))
    discord = FakeDiscordClient()
    orchestrator = RunOrchestrator(
        app_config=config,
        users=users,
        project_root=tmp_path,
        provider_factory=lambda provider_id: RecordingProvider(),
        llm_client=SyncLlmClient(),
        email_client=FakeEmailClient(),
        discord_client=discord,
        capability_check=_no_capability_check,
    )

    results = orchestrator.run(RunOptions(week_start=date(2026, 6, 1), dry_run=False))

    assert results[0].status == WorkflowStatus.COMPLETED
    assert any(
        "test-model" in m.description and "model-b" in m.description for m in discord.messages
    )


def test_batch_mode_skipped_for_auto_router_model_override(tmp_path, monkeypatch) -> None:
    users = [_user(tmp_path, "example")]

    def fail_if_called(*args, **kwargs):
        raise AssertionError("batch client must not be used for openrouter/auto")

    monkeypatch.setattr("meal_orchestrator.batch_coordinator.submit_batch", fail_if_called)

    class SyncLlmClient:
        def generate(self, request, **_kwargs):
            return LlmResult(
                structured=week_assessment(request.payload.menu), model=request.model, attempt=1
            )

    orchestrator = RunOrchestrator(
        app_config=_batch_app_config(tmp_path),
        users=users,
        project_root=tmp_path,
        provider_factory=lambda provider_id: RecordingProvider(),
        llm_client=SyncLlmClient(),
        email_client=FakeEmailClient(),
        discord_client=FakeDiscordClient(),
        capability_check=_no_capability_check,
    )

    results = orchestrator.run(
        RunOptions(week_start=date(2026, 6, 1), llm_model="openrouter/auto")
    )

    assert results[0].status == WorkflowStatus.COMPLETED


def _auto_router_batch_config(tmp_path, fallback_models: list[str]) -> AppConfig:
    config = _batch_app_config(tmp_path)
    return replace(
        config,
        llm=replace(config.llm, model="openrouter/auto", fallback_models=fallback_models),
    )


def test_batch_mode_with_auto_router_submits_with_fallback_models(
    tmp_path, monkeypatch
) -> None:
    users = [_user(tmp_path, "example")]
    attempted: list = []
    submitted: list = []
    rejecting = _rejecting({"model-b"}, submitted)

    def fake_submit_batch(rows, **kwargs):
        attempted.append(rows[0].model)
        return rejecting(rows, **kwargs)

    saved_states: list = []

    def fake_get_batch(batch_id, **_kwargs):
        saved_states.append(load_state(tmp_path / "batch_state"))
        return {"status": "completed", "results": []}  # row missing -> sync retry

    monkeypatch.setattr("meal_orchestrator.batch_coordinator.submit_batch", fake_submit_batch)
    monkeypatch.setattr("meal_orchestrator.batch_coordinator.get_batch", fake_get_batch)
    sync_models: list = []

    class RecordingLlmClient:
        def generate(self, request, **_kwargs):
            sync_models.append([request.model, *request.fallback_models])
            return LlmResult(
                structured=week_assessment(request.payload.menu), model=request.model, attempt=1
            )

    orchestrator = RunOrchestrator(
        app_config=_auto_router_batch_config(tmp_path, ["model-b", "model-c"]),
        users=users,
        project_root=tmp_path,
        provider_factory=lambda provider_id: RecordingProvider(),
        llm_client=RecordingLlmClient(),
        email_client=FakeEmailClient(),
        discord_client=FakeDiscordClient(),
        capability_check=_no_capability_check,
    )

    results = orchestrator.run(RunOptions(week_start=date(2026, 6, 1), dry_run=False))

    assert results[0].status == WorkflowStatus.COMPLETED
    assert attempted == ["model-b", "model-c"]
    assert saved_states[0].model == "model-c"
    assert saved_states[0].primary_model == "openrouter/auto"
    assert sync_models == [["openrouter/auto", "model-b", "model-c"]]


def test_batch_mode_with_auto_router_goes_sync_from_auto_router_when_every_fallback_rejected(
    tmp_path, monkeypatch
) -> None:
    users = [_user(tmp_path, "example")]
    monkeypatch.setattr(
        "meal_orchestrator.batch_coordinator.submit_batch", _rejecting({"model-b"}, [])
    )
    sync_models: list = []

    class RecordingLlmClient:
        def generate(self, request, **_kwargs):
            sync_models.append([request.model, *request.fallback_models])
            return LlmResult(
                structured=week_assessment(request.payload.menu), model=request.model, attempt=1
            )

    orchestrator = RunOrchestrator(
        app_config=_auto_router_batch_config(tmp_path, ["model-b"]),
        users=users,
        project_root=tmp_path,
        provider_factory=lambda provider_id: RecordingProvider(),
        llm_client=RecordingLlmClient(),
        email_client=FakeEmailClient(),
        discord_client=FakeDiscordClient(),
        capability_check=_no_capability_check,
    )

    results = orchestrator.run(RunOptions(week_start=date(2026, 6, 1), dry_run=False))

    assert results[0].status == WorkflowStatus.COMPLETED
    assert sync_models == [["openrouter/auto", "model-b"]]
