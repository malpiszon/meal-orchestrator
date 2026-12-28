from __future__ import annotations

import functools
import json
import logging
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import NamedTuple

from meal_orchestrator import __version__
from meal_orchestrator.artifacts import ArtifactStore, RunArtifacts
from meal_orchestrator.config import AppConfig, UserConfig
from meal_orchestrator.delivery import DiscordClient, EmailClient, MoWebClient
from meal_orchestrator.delivery.discord import COLOR_SUCCESS, COLOR_WARNING
from meal_orchestrator.delivery.mo_web import build_mo_web_payload
from meal_orchestrator.domain import (
    CanonicalDay,
    CanonicalMenu,
    DiscordMessage,
    EmailMessage,
    LlmRequest,
    LlmResult,
    ProviderMenuRequest,
    RunContext,
    WorkflowResult,
    WorkflowStatus,
)
from meal_orchestrator.llm import (
    LlmFailureDetails,
    OpenRouterClient,
    OpenRouterHttpError,
    OpenRouterResponseError,
)
from meal_orchestrator.ops_notifications import (
    notify_mo_web_delivery_failed,
    notify_user_message_failed,
)
from meal_orchestrator.prompt_builder import build_prompt_payload
from meal_orchestrator.providers import (
    MenuUnavailableError,
    ProviderAdapter,
    ProviderNormalizationError,
)
from meal_orchestrator.rendering.html import render_html
from meal_orchestrator.rendering.labels import SUBJECT_EMOJI, format_date_range
from meal_orchestrator.rendering.plain_text import render_plain_text
from meal_orchestrator.secrets import get_secret
from meal_orchestrator.worker_pool import NotifyOps, run_pool

logger = logging.getLogger(__name__)


@dataclass
class _LlmAttemptsSummary:
    """Running tally of every LLM attempt (across retries and model fallback)."""

    total_attempts: int = 0
    models_tried: list[str] = field(default_factory=list)
    total_cost: float = 0.0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0

    def add_attempt(self, response: object, outcome: dict) -> None:
        self.total_attempts += 1
        model = response.get("model") if isinstance(response, dict) else None
        if model is None:
            model = outcome.get("model")
        if model and model not in self.models_tried:
            self.models_tried.append(model)
        usage = response.get("usage") if isinstance(response, dict) else None
        if isinstance(usage, dict):
            cost = usage.get("cost")
            if isinstance(cost, (int, float)):
                self.total_cost += cost
            prompt_tokens = usage.get("prompt_tokens")
            if isinstance(prompt_tokens, int):
                self.total_prompt_tokens += prompt_tokens
            completion_tokens = usage.get("completion_tokens")
            if isinstance(completion_tokens, int):
                self.total_completion_tokens += completion_tokens

    def to_metadata(self) -> dict:
        return {
            "total_attempts": self.total_attempts,
            "models_tried": self.models_tried,
            "total_cost": round(self.total_cost, 8),
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
        }


@dataclass(frozen=True)
class WorkflowUsage:
    """cost/prompt_tokens/completion_tokens/duration_seconds for one `WorkflowResult`
    — the per-user counterpart to `BatchCoordinator.BatchUsageTotals`, so both
    "usage figures that are always computed and consumed together" cases in this
    codebase use the same shape (a small typed dataclass) rather than one using a
    dataclass and the other a bare dict.
    """

    cost: float | None
    prompt_tokens: int | None
    completion_tokens: int | None
    duration_seconds: float


@dataclass
class _WorkflowState:
    started_at: datetime
    status: WorkflowStatus = WorkflowStatus.FAILED
    model: str | None = None
    token_usage: dict | None = None
    error: str | None = None
    failed_step: str = "provider"
    llm_failure: LlmFailureDetails | None = None
    llm_attempts_summary: _LlmAttemptsSummary | None = None
    menu_notes: tuple[str, ...] = ()

    def usage(self) -> WorkflowUsage:
        """Shared by every `WorkflowResult` construction site so the derivation
        logic (including the batch-delivery fallback to `token_usage` when
        `llm_attempts_summary` is unset) lives in exactly one place.
        """
        summary = self.llm_attempts_summary
        token_usage = self.token_usage or {}
        return WorkflowUsage(
            cost=summary.total_cost if summary is not None else None,
            prompt_tokens=(
                summary.total_prompt_tokens
                if summary is not None
                else token_usage.get("prompt_tokens")
            ),
            completion_tokens=(
                summary.total_completion_tokens
                if summary is not None
                else token_usage.get("completion_tokens")
            ),
            duration_seconds=(datetime.now(UTC) - self.started_at).total_seconds(),
        )


@dataclass
class _MenuFetchOutcome:
    """Result of the sequential menu-fetch phase.

    If `result` is set, the user's workflow is already finished (fetch failed,
    or the menu isn't available yet) and no further work is needed. Otherwise
    `menu`/`artifacts`/`state`/`log_context` carry what the parallel remainder
    of the pipeline (`execute_from_menu`) needs to continue.
    """

    result: WorkflowResult | None = None
    menu: CanonicalMenu | None = None
    artifacts: RunArtifacts | None = None
    state: _WorkflowState | None = None
    log_context: dict | None = None


class PendingUser(NamedTuple):
    """A user whose menu was fetched successfully and is awaiting the second
    (LLM/email/Discord) phase of the pipeline — synchronous or via batch.
    """

    executor: UserWorkflowExecutor
    user: UserConfig
    run_context: RunContext
    outcome: _MenuFetchOutcome


class UserWorkflowExecutor:
    def __init__(
        self,
        *,
        app_config: AppConfig,
        provider: ProviderAdapter,
        llm_client: OpenRouterClient,
        email_client: EmailClient | None,
        discord_client: DiscordClient,
        project_root: Path,
        artifact_store: ArtifactStore | None = None,
        mo_web_client: MoWebClient | None = None,
    ) -> None:
        self.app_config = app_config
        self.provider = provider
        self.llm_client = llm_client
        self.email_client = email_client
        self.discord_client = discord_client
        self.project_root = project_root
        self.artifact_store = artifact_store or ArtifactStore()
        self.mo_web_client = mo_web_client

    def execute(self, user: UserConfig, run_context: RunContext) -> WorkflowResult:
        """Run the full per-user pipeline synchronously (menu fetch included).

        Convenience wrapper around `fetch_menu` + `execute_from_menu` for
        single-call/sequential use. Callers that need menu fetching to happen
        outside a parallel region (e.g. the orchestrator's two-phase run)
        should call `fetch_menu` and `execute_from_menu` separately instead.
        """
        outcome = self.fetch_menu(user, run_context)
        if outcome.result is not None:
            return outcome.result
        return self.execute_from_menu(
            user,
            run_context,
            outcome.menu,
            outcome.artifacts,
            outcome.state,
            outcome.log_context,
        )

    def fetch_menu(self, user: UserConfig, run_context: RunContext) -> _MenuFetchOutcome:
        """Run the menu-fetch step. Intended to be called sequentially per user —
        never from a worker thread — since concurrent requests to the menu
        provider risk looking like a burst/DOS as the number of users grows.
        """
        log_context = {
            "run_id": run_context.run_id,
            "user_id": user.id,
            "provider": run_context.provider_id,
            "week_start": run_context.week_start.isoformat(),
            "worker": threading.current_thread().name,
        }
        artifacts = self.artifact_store.for_run(run_context.run_id, user.id)
        state = _WorkflowState(started_at=datetime.now(UTC))

        logger.info("user workflow started", extra={**log_context, "step": "start"})
        try:
            menu, state.menu_notes = self._fetch_menu(user, run_context, artifacts, log_context)
            return _MenuFetchOutcome(
                menu=menu, artifacts=artifacts, state=state, log_context=log_context
            )
        except ProviderNormalizationError as exc:
            if exc.raw_response is not None:
                artifacts.save_provider_raw(exc.raw_response)
            state.error = str(exc)
            logger.error(
                "provider normalization failed",
                exc_info=True,
                extra={**log_context, "step": "provider", "error": state.error},
            )
            result = WorkflowResult(
                user_id=user.id,
                status=WorkflowStatus.FAILED,
                detail=state.error,
                failed_step=state.failed_step,
            )
        except MenuUnavailableError as exc:
            if exc.raw_response is not None:
                artifacts.save_provider_raw(exc.raw_response)
            state.error = str(exc)
            logger.info("menu unavailable", extra={**log_context, "step": "provider"})
            state.status = WorkflowStatus.MENU_UNAVAILABLE
            self._notify_menu_unavailable(user, run_context, log_context)
            result = WorkflowResult(
                user_id=user.id,
                status=WorkflowStatus.MENU_UNAVAILABLE,
                detail=state.error,
            )
        except Exception as exc:
            result = self._generic_failure_result(user, state, log_context, exc)
        self._save_metadata(artifacts, user, run_context, state)
        return _MenuFetchOutcome(result=result)

    def execute_from_menu(
        self,
        user: UserConfig,
        run_context: RunContext,
        menu: CanonicalMenu,
        artifacts: RunArtifacts,
        state: _WorkflowState,
        log_context: dict,
    ) -> WorkflowResult:
        """Run prompt build -> LLM -> email -> Discord notify for an already-fetched
        menu. Safe to call concurrently across users — this is the unit of work
        submitted to the orchestrator's thread pool.
        """
        log_context = {**log_context, "worker": threading.current_thread().name}
        try:
            state.failed_step = "prompt"
            llm_request = self.build_llm_request(user, run_context, menu, log_context)
            artifacts.save_llm_request(llm_request)

            state.failed_step = "llm"
            llm_result = self._generate_plan(llm_request, artifacts, state, log_context)
            state.model = llm_result.model
            state.token_usage = llm_result.token_usage

            state.failed_step = "email"
            self._deliver_email(user, run_context, menu, llm_result, state.menu_notes, log_context)

            # Best effort and never raises, so it leaves failed_step alone.
            mo_web_delivered = self._deliver_to_mo_web(
                user, run_context, menu, llm_result, artifacts, log_context
            )

            state.failed_step = "discord"
            self._notify_plan_ready(user, run_context, mo_web_delivered, log_context)

            logger.info("user workflow completed", extra={**log_context, "step": "complete"})
            state.status = WorkflowStatus.COMPLETED
            retry_count = llm_result.attempt - 1
            return WorkflowResult(
                user_id=user.id,
                status=WorkflowStatus.COMPLETED,
                retry_count=retry_count,
                model=llm_result.model,
                menu_notes=state.menu_notes,
                **asdict(state.usage()),
            )
        except Exception as exc:
            return self._generic_failure_result(user, state, log_context, exc)
        finally:
            self._save_metadata(artifacts, user, run_context, state)

    def execute_from_llm_result(
        self,
        user: UserConfig,
        run_context: RunContext,
        menu: CanonicalMenu,
        llm_result: LlmResult,
        artifacts: RunArtifacts,
        state: _WorkflowState,
        log_context: dict,
    ) -> WorkflowResult:
        """Deliver an already-generated LLM result via email + Discord.

        Mirrors the tail of `execute_from_menu` after the LLM call — for use
        when the LLM step already happened out-of-process (an OpenRouter batch
        result), so there's nothing left to build/call, only to deliver.

        Unlike `execute_from_menu`, this never populates `state.llm_attempts_summary`
        (that only exists inside `_generate_plan`'s retry loop, which a batch
        delivery skips entirely) — so a batch-delivered row's metadata.json has
        no `total_cost`, and `token_usage` here never carries a `cost` key either.
        That's not an oversight: OpenRouter only reports cost once per batch,
        aggregated across every row (see ArtifactStore.save_batch_result /
        <run_id>/batch_result.json, and the aggregate usage folded into
        <run_id>/metadata.json by BatchCoordinator), not per row, so there's
        no real per-row figure to attribute here.
        """
        log_context = {**log_context, "worker": threading.current_thread().name}
        try:
            state.failed_step = "save_llm_response"
            artifacts.save_llm_response(llm_result)
            state.model = llm_result.model
            state.token_usage = llm_result.token_usage

            state.failed_step = "email"
            self._deliver_email(user, run_context, menu, llm_result, state.menu_notes, log_context)

            # Best effort and never raises, so it leaves failed_step alone.
            mo_web_delivered = self._deliver_to_mo_web(
                user, run_context, menu, llm_result, artifacts, log_context
            )

            state.failed_step = "discord"
            self._notify_plan_ready(user, run_context, mo_web_delivered, log_context)

            logger.info("user workflow completed", extra={**log_context, "step": "complete"})
            state.status = WorkflowStatus.COMPLETED
            # usage()'s cost comes out None here since llm_attempts_summary is
            # never set on this path — see the docstring above for why.
            return WorkflowResult(
                user_id=user.id,
                status=WorkflowStatus.COMPLETED,
                retry_count=0,
                model=llm_result.model,
                menu_notes=state.menu_notes,
                **asdict(state.usage()),
            )
        except Exception as exc:
            return self._generic_failure_result(user, state, log_context, exc)
        finally:
            self._save_metadata(artifacts, user, run_context, state)

    def _generic_failure_result(
        self, user: UserConfig, state: _WorkflowState, log_context: dict, exc: Exception
    ) -> WorkflowResult:
        """Build the FAILED result for any exception not specifically handled above."""
        state.error = str(exc)
        state.llm_failure = _llm_failure_details(exc)
        logger.error(
            "user workflow failed",
            exc_info=True,
            extra={**log_context, "step": "failed", "error": state.error},
        )
        retry_count = state.llm_failure.attempt - 1 if state.llm_failure is not None else None
        return WorkflowResult(
            user_id=user.id,
            status=WorkflowStatus.FAILED,
            detail=state.error,
            failed_step=state.failed_step,
            retry_count=retry_count,
            **asdict(state.usage()),
        )

    def _fetch_menu(
        self,
        user: UserConfig,
        run_context: RunContext,
        artifacts: RunArtifacts,
        log_context: dict,
    ) -> tuple[CanonicalMenu, tuple[str, ...]]:
        provider_result = self.provider.get_canonical_week_menu(
            ProviderMenuRequest(
                week_start=run_context.week_start,
                week_end=run_context.week_end,
                provider_offering_id=user.provider_offering_id,
                user_id=user.id,
                purchased_meals=user.purchased_meals,
            )
        )
        menu = provider_result.menu
        if provider_result.raw_response is not None:
            artifacts.save_provider_raw(provider_result.raw_response)
        artifacts.save_canonical_menu(menu)
        _ensure_complete_requested_menu(menu, user)
        menu_notes = check_dish_counts(menu, self.provider.expected_variants_per_meal)
        if menu_notes:
            logger.warning(
                "menu has fewer dishes than usual",
                extra={**log_context, "step": "provider", "menu_notes": list(menu_notes)},
            )
        logger.info(
            "provider menu normalized",
            extra={
                **log_context,
                "step": "provider",
                "days": len(menu.days),
                "payload_bytes": _json_size(menu),
            },
        )
        return menu, menu_notes

    def build_llm_request(
        self,
        user: UserConfig,
        run_context: RunContext,
        menu: CanonicalMenu,
        log_context: dict,
    ) -> LlmRequest:
        prompt_payload = build_prompt_payload(
            app_prompt_file=self.project_root / "prompts" / "app.md",
            user_prompt_file=self.project_root / user.prompt_file,
            menu=menu,
        )
        logger.info("prompt payload built", extra={**log_context, "step": "prompt"})
        default_model = self.app_config.llm.model
        if run_context.dry_run:
            default_model = self.app_config.llm.dry_run_model or default_model
        return LlmRequest(
            model=run_context.llm_model or default_model,
            payload=prompt_payload,
            timeout_seconds=self.app_config.llm.timeout_seconds,
            # Fallback models are sized/priced for the prod model; carrying them into a
            # dry run would undercut dry_run_model's whole purpose of keeping cost down.
            fallback_models=[] if run_context.dry_run else self.app_config.llm.fallback_models,
        )

    def _generate_plan(
        self,
        request: LlmRequest,
        artifacts: RunArtifacts,
        state: _WorkflowState,
        log_context: dict,
    ) -> LlmResult:
        state.llm_attempts_summary = _LlmAttemptsSummary()

        def _on_attempt(
            attempt: int, feedback: str | None, response: object, outcome: dict
        ) -> None:
            artifacts.save_llm_attempt(
                attempt,
                {"attempt": attempt, "feedback_sent": feedback, "response": response, **outcome},
            )
            state.llm_attempts_summary.add_attempt(response, outcome)

        result = self.llm_client.generate(request, on_attempt=_on_attempt)
        artifacts.save_llm_response(result)
        logger.info("llm result generated", extra={**log_context, "step": "llm"})
        return result

    def _deliver_email(
        self,
        user: UserConfig,
        run_context: RunContext,
        menu: CanonicalMenu,
        llm_result: LlmResult,
        menu_notes: tuple[str, ...],
        log_context: dict,
    ) -> None:
        if run_context.dry_run or self.email_client is None:
            logger.info("email delivery skipped", extra={**log_context, "step": "email"})
            return
        try:
            self.email_client.send(
                EmailMessage(
                    to=user.email,
                    from_address=self.app_config.delivery.email_from,
                    subject=(
                        f"{SUBJECT_EMOJI} Meal plan for "
                        f"{format_date_range(run_context.week_start, run_context.week_end)}"
                    ),
                    body=render_plain_text(
                        llm_result.structured, menu, run_context.run_id, menu_notes
                    ),
                    html_body=render_html(
                        llm_result.structured, menu, run_context.run_id, menu_notes
                    ),
                ),
                idempotency_key=f"{run_context.run_id}:{user.id}:email",
            )
        except Exception as exc:
            logger.error(
                "email delivery failed",
                exc_info=True,
                extra={**log_context, "step": "email", "error": str(exc)},
            )
            raise

    def _notify_plan_ready(
        self,
        user: UserConfig,
        run_context: RunContext,
        mo_web_delivered: bool,
        log_context: dict,
    ) -> None:
        if not _discord_enabled(run_context, user):
            logger.info(
                "discord notification skipped",
                extra={
                    **log_context,
                    "step": "discord",
                    "reason": _discord_disabled_reason(run_context, user),
                },
            )
            return
        where = "Check it in your email."
        if mo_web_delivered and self.mo_web_client is not None:
            # No trailing period: Discord could take it as part of the URL.
            where = (
                "Check it in your email or at "
                f"{self.mo_web_client.dashboard_url}"
            )
        self._send_user_message(
            user,
            run_context,
            title="Meal plan ready",
            description=(
                f"Hey <@{user.discord_user_id}>, your meal plan for "
                f"{format_date_range(run_context.week_start, run_context.week_end)} "
                f"is ready. {where}"
            ),
            color=COLOR_SUCCESS,
            log_context=log_context,
        )

    def _send_user_message(
        self,
        user: UserConfig,
        run_context: RunContext,
        *,
        title: str,
        description: str,
        color: int,
        log_context: dict,
    ) -> None:
        """Best effort: a failure alerts ops and never fails the user's workflow."""
        try:
            self.discord_client.notify(
                DiscordMessage(
                    webhook_env=user.discord_webhook_env,
                    run_id=run_context.run_id,
                    title=title,
                    description=description,
                    color=color,
                    mention_user_id=user.discord_user_id,
                )
            )
            logger.info("discord notification processed", extra={**log_context, "step": "discord"})
        except Exception as exc:
            logger.warning(
                "discord user notification failed (best effort)",
                exc_info=True,
                extra={**log_context, "step": "discord", "title": title, "error": str(exc)},
            )
            notify_user_message_failed(
                discord_client=self.discord_client,
                app_config=self.app_config,
                run_id=run_context.run_id,
                user_id=user.id,
                title=title,
                error=exc,
            )

    def _deliver_to_mo_web(
        self,
        user: UserConfig,
        run_context: RunContext,
        menu: CanonicalMenu,
        llm_result: LlmResult,
        artifacts: RunArtifacts,
        log_context: dict,
    ) -> bool:
        """Return whether the week reached mo-web, so the Discord message links to it."""
        if run_context.dry_run or self.mo_web_client is None:
            logger.info("mo-web delivery skipped", extra={**log_context, "step": "mo_web"})
            return False
        try:
            payload = build_mo_web_payload(
                menu, llm_result.structured, user.email, run_context.run_id
            )
            # Saved before sending: it's what an operator re-POSTs after a failure.
            artifacts.save_mo_web_payload(payload)
            self.mo_web_client.send(payload)
        except Exception as exc:
            cause = getattr(exc, "last_exception", exc)
            logger.warning(
                "mo-web delivery failed (best effort)",
                exc_info=True,
                extra={
                    **log_context,
                    "step": "mo_web",
                    "error": str(exc),
                    "response_body": getattr(cause, "response_body", None),
                },
            )
            notify_mo_web_delivery_failed(
                discord_client=self.discord_client,
                app_config=self.app_config,
                run_id=run_context.run_id,
                user_id=user.id,
                week_start=run_context.week_start,
                error=exc,
            )
            return False
        return True

    def _notify_menu_unavailable(
        self, user: UserConfig, run_context: RunContext, log_context: dict
    ) -> None:
        if not _discord_enabled(run_context, user):
            return
        self._send_user_message(
            user,
            run_context,
            title="Menu not available yet",
            description=(
                f"Hey <@{user.discord_user_id}>, the menu for "
                f"{format_date_range(run_context.week_start, run_context.week_end)} "
                "is not available yet."
            ),
            color=COLOR_WARNING,
            log_context=log_context,
        )

    def _save_metadata(
        self,
        artifacts: RunArtifacts,
        user: UserConfig,
        run_context: RunContext,
        state: _WorkflowState,
    ) -> None:
        metadata: dict = {
            "app_version": __version__,
            "run_id": run_context.run_id,
            "user_id": user.id,
            "provider": run_context.provider_id,
            "week_start": run_context.week_start.isoformat(),
            "week_end": run_context.week_end.isoformat(),
            "final_model": state.model,
            "token_usage": state.token_usage,
            "started_at": state.started_at.isoformat(),
            "ended_at": datetime.now(UTC).isoformat(),
            "status": str(state.status),
        }
        if state.error is not None:
            metadata["error"] = state.error
        if state.menu_notes:
            metadata["menu_notes"] = list(state.menu_notes)
        if state.status == WorkflowStatus.FAILED:
            metadata["failed_step"] = state.failed_step
        if state.llm_attempts_summary is not None:
            metadata["llm_attempts_summary"] = state.llm_attempts_summary.to_metadata()
        if state.llm_failure is not None:
            metadata["llm_failure"] = state.llm_failure.to_metadata()
        artifacts.save_metadata(metadata)


def process_pending_synchronously(
    pending: dict[str, PendingUser],
    max_concurrent_users: int,
    run_id: str,
    notify_ops: NotifyOps,
) -> dict[str, WorkflowResult]:
    """Run prompt -> LLM -> email -> Discord for every user whose menu was
    fetched successfully, bounded by max_concurrent_users.

    This is the "normal" (non-batch) remainder-of-pipeline path, and also
    what batch processing falls back to for a whole run (batch unavailable/
    timed out) or an individual row (batch row failed/missing).
    """
    work_items = {
        user_id: functools.partial(
            pending_user.executor.execute_from_menu,
            pending_user.user,
            pending_user.run_context,
            pending_user.outcome.menu,
            pending_user.outcome.artifacts,
            pending_user.outcome.state,
            pending_user.outcome.log_context,
        )
        for user_id, pending_user in pending.items()
    }
    return run_pool(
        work_items,
        max_concurrent_users,
        run_id=run_id,
        notify_ops=notify_ops,
        worker_label="user workflow worker",
    )


def _discord_enabled(run_context: RunContext, user: UserConfig) -> bool:
    return _discord_disabled_reason(run_context, user) is None


def _discord_disabled_reason(run_context: RunContext, user: UserConfig) -> str | None:
    if run_context.dry_run:
        return "dry run"
    if not user.discord_webhook_env or not user.discord_user_id:
        return "not configured"
    if not get_secret(user.discord_webhook_env):
        return "secret not set"
    return None


def _json_size(menu) -> int:
    return len(json.dumps(menu.to_compact_dict(), ensure_ascii=False).encode("utf-8"))


def _ensure_complete_requested_menu(menu: CanonicalMenu, user: UserConfig) -> None:
    days_by_date = {day.date: day for day in menu.days}
    current = menu.week_start
    while current <= menu.week_end:
        day = days_by_date.get(current)
        if day is None:
            raise MenuUnavailableError(
                f"missing purchased meals for requested date: {current.isoformat()}"
            )
        meals_by_type = {meal.type: meal for meal in day.meals}
        for purchased_meal in user.purchased_meals:
            meal = meals_by_type.get(purchased_meal.type)
            if meal is None:
                raise MenuUnavailableError(
                    "missing purchased meal "
                    f"{purchased_meal.type} for requested date: {current.isoformat()}"
                )
            if not meal.variants:
                raise MenuUnavailableError(
                    f"purchased meal {purchased_meal.type} for requested date "
                    f"{current.isoformat()} has no variants"
                )
        current += timedelta(days=1)


def check_dish_counts(
    menu: CanonicalMenu, expected_variants_per_meal: Callable[[str], int | None]
) -> tuple[str, ...]:
    """Check each day's dish count per meal against what the provider usually offers.

    More dishes than expected means our grouping of the provider's data is
    wrong, so it fails. Fewer is a real (if shorter) menu, e.g. a holiday one:
    it is delivered, and this returns one note per such day so the user knows
    the scores cover fewer options. Zero dishes never gets here: the menu
    counts as unavailable (`_ensure_complete_requested_menu`).
    """
    notes: list[str] = []
    for day in menu.days:
        checked = 0
        short: list[tuple[str, int, int]] = []
        for meal in day.meals:
            expected = expected_variants_per_meal(meal.type)
            if expected is None:
                continue
            checked += 1
            count = len(meal.variants)
            if count > expected:
                raise ProviderNormalizationError(
                    f"{day.date.isoformat()}: expected {expected} dishes for meal type "
                    f"{meal.type!r}, got {count}"
                )
            if count < expected:
                short.append((meal.type, count, expected))
        if short:
            notes.append(_day_menu_note(day, short, checked))
    return tuple(notes)


def _day_menu_note(day: CanonicalDay, short: list[tuple[str, int, int]], checked: int) -> str:
    label = day.date.strftime("%d.%m")
    counts = {(count, expected) for _, count, expected in short}
    if len(short) == checked and len(counts) == 1:
        count, expected = counts.pop()
        option_word = "option" if count == 1 else "options"
        return f"{label}: {count} {option_word} per meal instead of {expected}"
    meals = ", ".join(f"{meal_type} {count}/{expected}" for meal_type, count, expected in short)
    return f"{label}: {meals}"


def _llm_failure_details(exc: Exception) -> LlmFailureDetails | None:
    if isinstance(exc, (OpenRouterHttpError, OpenRouterResponseError)):
        return exc.details
    last_exception = getattr(exc, "last_exception", None)
    if isinstance(last_exception, (OpenRouterHttpError, OpenRouterResponseError)):
        return last_exception.details
    return None
