# meal-orchestrator

[![GitHubPackage][GitHubPackageBadge]][GitHubPackageLink]
[![DockerPublishing][DockerPublishingBadge]][DockerLink]
[![DockerSize][DockerSizeBadge]][DockerLink]
[![DockerPulls][DockerPullsBadge]][DockerLink]

A scheduled automation service that fetches a diet catering provider's weekly
menu, filters it down to what a user actually purchased, asks an LLM (via
OpenRouter) to score and justify every meal variant, and delivers the result
by email and Discord.

## Workflow

Before processing any user, the run verifies the configured LLM model (and
any configured `llm.fallback_models`) support structured JSON outputs on
OpenRouter, failing the whole run early if any of them don't.

For each configured user, per run:

1. Fetch the provider's menu for the target week (Monday–Friday).
2. Normalize the raw provider response into a compact canonical menu
   (purchased meal types and sizes only), and check each day's dish count
   per meal against what the provider usually offers: more fails the
   user's workflow, fewer (e.g. a holiday menu) is delivered with a
   one-line-per-day menu note in the email and the ops notification.
3. Build a prompt from the app-level rules (`prompts/app.md`), the user's own
   instructions, and the canonical menu.
4. Send the prompt to an LLM through OpenRouter, requesting a structured
   assessment (score + justifications for every meal variant), retrying with
   feedback if the response is malformed or incomplete.
5. Render the assessment as plain text and email it.
6. Optionally deliver the week (menu + every variant's score) to the mo-web
   dashboard, best-effort (`delivery.mo_web`, see `delivery/mo_web.py`).
7. Post a Discord notification that mentions the user and points to the
   email, plus a link to the mo-web dashboard when step 6 succeeded.

A run fetches every user's menu (step 1) sequentially, one at a time — this
is deliberate, so a growing number of users never sends concurrent requests
to the menu provider. Once a user's menu is fetched, the remaining steps
(2-6) run in parallel across users, bounded by `runtime.max_concurrent_users`
(default 5). The run also sends an operational Discord notification per user
summarizing success/failure (batch mode, see Known limitations, instead
summarizes successes into one message and only pages per-user on failure).
Every Discord message has the app version and the run id in its footer; green
means success, blue information, orange a warning and red an error.
If a user's menu isn't published yet for the target week, that user's
LLM/email/delivery steps are skipped and a status notification is sent
instead of treating it as an error.

## Features

- Multi-user configuration, run all users or a single one (`--user`).
- Pluggable provider adapters; `ntfy` is the working integration, plus a
  minimal `example_provider` used for tests and as a template.
- OpenRouter LLM client requesting structured JSON output (per-variant score
  and justifications), with configurable model, timeout, and retries; empty,
  provider-error, malformed, or incomplete completions retry (with feedback
  telling the model what to fix), while filtered or truncated completions
  stop the user's workflow without delivery. A capability check rejects
  models without structured-output support before any user is processed. An
  optional `llm.dry_run_model` is used instead of `llm.model` during
  `--dry-run` runs, so validation runs can use a cheaper model. An optional
  `llm.fallback_models` list gives each configured model its own full retry
  budget in order: once the primary model's retries are exhausted, the next
  model is tried the same way, and so on, instead of failing the whole run.
  (OpenRouter's own `models` array looked like a simpler way to do this, but
  it doesn't fail over for the embedded-error-in-a-200-response shape rate
  limits actually use, so the client drives the switch itself.) Fallback is
  omitted during `--dry-run` runs so a rate-limited dry run can't escalate
  past `dry_run_model`'s cost tier. The model can also be `openrouter/auto`
  (OpenRouter's Auto Router), tuned via the optional `llm.auto_router`
  block (see `config/app.example.yaml`); it has no batch endpoint, so in
  batch mode the batch is submitted with `llm.fallback_models` (then
  required) while synchronous calls still start from the Auto Router. An
  optional `llm.reasoning_effort` is sent to every model as OpenRouter's
  `reasoning.effort`; when omitted, the model's default applies. Since
  synchronous requests set `provider.require_parameters`, setting it
  restricts their routing (including fallbacks and the Auto Router) to
  models/providers that support reasoning; others fail with a 404. Batch
  requests can't set it: OpenRouter's batch API doesn't support it.
- Email delivery via Resend, Discord notifications via webhooks (per-user and
  operational), both optional and independently configurable.
- `--dry-run` mode that runs the full pipeline (including the LLM call)
  without sending email or Discord messages.
- Debug artifacts under `artifacts/<run_id>/`, one directory per run: a
  run-level `metadata.json` (mode, week, participating users, and — for
  batch runs — the batch id/status and OpenRouter's aggregate cost/usage,
  since OpenRouter only ever reports cost once per batch, not per row), plus
  a `<user_id>/` subdirectory per participating user (raw provider response,
  canonical menu, LLM request/response, per-attempt LLM trail including
  rejected attempts, and that user's own `metadata.json` with LLM
  diagnostics and the failed step). When batch mode is used, the raw
  OpenRouter batch response (every row's output) is also saved once per run
  as `<run_id>/batch_result.json` rather than logged. Cleanup is
  retention-based (`retention_days`) and keeps the most recent `max_runs`
  run directories.
- Structured JSON logging to stdout.

## Project structure

```
src/meal_orchestrator/
  cli.py            entrypoint: argument parsing, required-secret check
  secrets.py        secret lookup: mounted file first, env var fallback
  orchestrator.py    run-level orchestration: user selection, target week, sequential menu fetch then bounded-parallel remainder, operational notifications
  workflow.py         per-user workflow: fetch -> normalize -> prompt -> LLM -> email -> Discord
  batch_coordinator.py OpenRouter batch subsystem: submit/resume, run lock, poll-with-timeout-fallback, per-row delivery
  batch_runner.py       batch subsystem mechanism: durable pending-batch state, cross-process lock file, generic poll loop
  worker_pool.py       generic bounded thread pool shared by the plain and batch delivery paths
  ops_notifications.py formats and sends the per-user and capability-check-failure operational Discord notifications
  config/              YAML loading and config dataclasses
  domain/              shared dataclasses (canonical menu, requests/results, workflow status)
  providers/           provider adapters, one package per provider
  llm/                 OpenRouter client, model capability check, OpenRouter batch API client (openrouter_batch.py)
  rendering/           renders a structured LLM assessment to plain text
  delivery/            Resend email client, Discord webhook client, mo-web delivery client
  observability/       structured logging setup
  artifacts.py         per-run debug artifact persistence
  retries.py           shared retry/backoff helper
  http.py              shared HTTP request helper
tests/
  unit/                unit tests, mocked HTTP, fakes for delivery clients
  fixtures/            captured raw/canonical provider payloads
config/
  app.example.yaml     runtime settings
  users.example.yaml   per-user settings
prompts/
  app.md                common rules sent to the LLM for every user
  example.md            template for a per-user prompt file
  {user}.local.md        per-user prompt files (gitignored), referenced from users.yaml
```

## Configuration

Copy the example files and edit them:

- `config/app.example.yaml` — timezone, max concurrent users, LLM
  model/timeout/retries/fallback models, default provider, delivery settings,
  artifact retention.
- `config/users.example.yaml` — one entry per user: provider, provider
  offering id, email, Discord ids, prompt file, and purchased meals (type +
  size).
- `prompts/example.md` — template for a user's own prompt file (their
  personal context and preferences, in any language); copy it to
  `prompts/<user>.local.md` and point that user's `prompt_file` at it.

Secrets never come from YAML. Each one is looked up by name, first as a file,
then as an environment variable:

1. `<secrets dir>/<name lower-cased>`, e.g. `/run/secrets/openrouter_api_key`.
   The secrets dir is `$MEAL_ORCHESTRATOR_SECRETS_DIR`, default `/run/secrets`
   (Docker's secrets location; mount a Kubernetes Secret volume there). Surrounding
   whitespace is stripped. If the file exists it wins, even when empty (then
   the secret counts as unset). A file that exists but can't be read stops
   the run with an error for `OPENROUTER_API_KEY`; for an optional secret it
   logs a warning and that feature is skipped, as if the secret were absent.
   A value with a control character inside it (e.g. a line break), from a
   file or the environment, is treated the same way.
   Secret names may contain only letters, digits and `_` (checked when the
   config loads).
   Values from files are never copied into the process environment.
2. Otherwise the environment variable with the name as given, e.g.
   `OPENROUTER_API_KEY`.

Config fields ending in `_env` (`token_env`, `discord_webhook_env`,
`operational_discord_webhook_env`) hold such a secret name. The secrets:

- `OPENROUTER_API_KEY` — required; the process exits before doing anything
  else if it's missing.
- `RESEND_API_KEY` — optional; email delivery is skipped when absent.
- `DISCORD_OPS_WEBHOOK_URL` — optional; operational notifications are
  skipped when absent.
- `delivery.mo_web.token_env` (e.g. `MO_WEB_TOKEN`) — optional; mo-web
  delivery is skipped with a warning when absent.
- Each user's `discord_webhook_env` (referenced by name from
  `users.yaml`) — optional; that user's Discord notification is skipped when
  absent.

## Local development

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Running the application

```bash
meal-orchestrator --config config/app.example.yaml --users config/users.example.yaml --dry-run
```

Flags:

| Flag | Purpose |
| --- | --- |
| `--config` | Path to the app config YAML (default `config/app.example.yaml`) |
| `--users` | Path to the users config YAML (default `config/users.example.yaml`) |
| `--user` | Run a single user by id instead of all enabled users |
| `--provider` | Override the configured provider for this run |
| `--week-start` | Run against a specific week (`YYYY-MM-DD`), instead of the nearest upcoming Monday |
| `--dry-run` | Run the full pipeline including the LLM call, but skip email/Discord delivery |
| `--llm-model` | Override the configured OpenRouter model |
| `--max-concurrent-users` | Override `runtime.max_concurrent_users` for this run |
| `--log-level` | Log level (default `INFO`) |

Exit code is `0` if every user's workflow completed (including expected
menu-unavailable outcomes), `1` if any user's workflow failed.

## Testing

```bash
ruff check .
pytest
```

Provider normalizers are tested against captured fixture payloads; delivery
and LLM clients are tested against mocked HTTP responses, not real network
calls.

## Docker

```bash
docker compose run --rm meal-orchestrator --dry-run
```

CI builds the image on every push/PR to validate it, but only publishes it
when a version tag is released. Released images are published to both GHCR
and Docker Hub as `ghcr.io/malpiszon/meal-orchestrator` and
`malpiszon/meal-orchestrator`, tagged `<major>.<minor>.<patch>`,
`<major>.<minor>`, `<major>`, and `latest`:

```bash
docker run --rm ghcr.io/malpiszon/meal-orchestrator:latest --help
```

## Versioning

The application version is derived entirely from Git tags via
`setuptools_scm` — there is no version string to bump in the codebase.
Pushing a tag matching `vX.Y.Z` triggers the release workflow, which builds
and publishes the Docker image and creates the GitHub Release with
auto-generated notes. Releases can also be tagged automatically or via a
manual trigger; see `.github/workflows/auto-release.yml`.
The release workflow then starts the deploy of the new image to the home lab.

## Adding a new provider

1. Add a `providers/<name>/` package with a client (raw HTTP fetch, with
   retry for transient failures) and a normalizer (raw response -> canonical
   menu). Each `MealVariant.provider_meal_id` must be the provider's
   dish-level id, stable across weeks and sizes (mo-web keys meals by it).
2. Implement a class extending the `ProviderAdapter` base class in
   `providers/__init__.py`: a `provider_id` attribute and
   `get_canonical_week_menu(request) -> ProviderResult`. Optionally override
   `expected_variants_per_meal(meal_type)` if the provider normally offers a
   fixed dish-variant count per meal type (default: no check); the workflow
   applies the same rule to every provider (`workflow.check_dish_counts`).
3. Raise `MenuUnavailableError` for expected non-availability (e.g. the
   provider hasn't published a given week/size yet) and
   `ProviderNormalizationError` for malformed/unexpected data — these are
   handled differently by the workflow (status notification vs. failure).
4. Register the provider id in `build_provider_adapter()` in
   `providers/__init__.py`.
5. Add normalizer tests against fixture payloads, and point a user's
   `provider` field at the new id.

## Design principles

- **Sequential menu fetch, bounded-parallel remainder.** One process, one CLI
  entrypoint. Menu fetching always runs sequentially, one user at a time, to
  avoid bursting the menu provider as the user count grows. Once a user's
  menu is fetched, the rest of that user's pipeline (prompt, LLM, email,
  Discord) runs on a thread pool bounded by `runtime.max_concurrent_users`,
  independently of other users. Threads (not asyncio) were chosen because the
  workload is I/O-bound and the codebase has no existing async code — see
  `UserWorkflowExecutor.fetch_menu`/`execute_from_menu` in `workflow.py` and
  the two-phase loop in `RunOrchestrator.run`.
- **Provider-specific normalizers.** Each provider owns its own raw-response
  parsing and canonical transformation rather than sharing a generic parser
  — provider APIs are inconsistent enough that a shared abstraction would be
  premature.
- **Direct OpenRouter boundary.** No generic `LlmClient` interface — the
  workflow calls `OpenRouterClient` directly. OpenRouter already abstracts
  over multiple model providers, so the extra layer isn't worth it until
  batch/async execution is needed.
- **Batch mechanism vs. policy, split across three files.** `batch_runner.py`
  holds only durable-state I/O, cross-process locking, and a generic
  poll-until-terminal loop — no OpenRouter or orchestration knowledge.
  `batch_coordinator.py`'s `BatchCoordinator` owns the actual batch policy
  (submit-or-resume, timeout fallback, per-row delivery/retry) and is a
  collaborator `RunOrchestrator` delegates to once menus are fetched, the
  same way it already delegates per-user work to `UserWorkflowExecutor`.
  `worker_pool.py`'s `run_pool` is the bounded-thread-pool driver shared by
  the plain and batch delivery paths, since both need identical "one result
  per user, a worker exception becomes a FAILED result" semantics.
- **Menu unavailability is an expected outcome, not an error.** It short-
  circuits a user's workflow (skip LLM/email, send a status notification)
  rather than failing the run.
- **Retry vs. fail-fast vs. best-effort, chosen per step.** Provider fetch
  and OpenRouter calls retry transient errors with backoff; config loading
  and normalization fail fast; email delivery retries and blocks the
  workflow on exhaustion; Discord notifications and mo-web delivery are
  best-effort and never block or fail a run (a failed user notification or
  mo-web delivery sends an ops alert; `mo_web_payload.json` in the user's
  artifacts can be re-POSTed).
- **File-based configuration.** YAML, plus secret files or environment variables;
  no database — adequate for a small, fixed set of users on a weekly
  schedule.
- **English-only messaging for now.** Logs and Discord messages are English
  to avoid taking on i18n before it's needed.

## Known limitations

- No web UI or database; everything is driven by CLI + YAML config.
- Optional OpenRouter batch mode (`llm.batch.enabled`, beta on OpenRouter's
  side, disabled by default, always bypassed for dry runs) submits every
  user's LLM request as one batch for a ~50% token-price discount. A run
  blocks internally (backoff-polling) for up to `llm.batch.max_wait_hours`
  instead of returning within minutes, so the scheduler/container running it
  must allow that long an execution. A rate-limited (429) submission is retried twice first (waiting until `X-RateLimit-Reset` when reported, else a fixed backoff). If OpenRouter rejects the model itself (e.g. no `:batch` endpoint), the batch is resubmitted with each of `llm.fallback_models` in turn. On submission failure (all models rejected), timeout or failure it falls back to
  synchronous per-user calls (with an ops Discord alert); a batch row that
  individually fails or is missing gets that same synchronous retry +
  fallback_models resilience (and the same real-time per-user notification
  plain sync mode gets), with one aggregate alert if any row needed it. Rows
  actually delivered from the batch only page immediately per-user on
  failure; successes are folded into one "Batch run summary" notification
  sent once delivery finishes, since the batch resolves every row together
  rather than at genuinely different times. A "Batch submitted" ops
  notification (with the polling deadline) is sent when the batch is accepted.
  `llm.batch.state_dir` (required when enabled) holds the durable resume
  state and cross-process lock — point it at a persistent mount, the same
  one `artifacts.path` uses, not the container's ephemeral working
  directory, or a crash loses the ability to resume. OpenRouter has no
  cancel-batch endpoint, so an abandoned batch keeps billing after a timeout
  fallback — keep `max_wait_hours` comfortably above typical turnaround to
  make that rare.
- If any purchased meal is missing for any day in the target week, that
  user's entire run is treated as menu-unavailable — there's no
  partial-week handling.
- No exactly-once delivery guarantee for email/Discord.
- No internal scheduler — a weekly run must be triggered externally (cron,
  systemd timer, CI schedule, etc.).

[GitHubPackageBadge]: https://img.shields.io/github/actions/workflow/status/malpiszon/meal-orchestrator/release.yml?label=GHCR
[GitHubPackageLink]: https://github.com/malpiszon/meal-orchestrator/pkgs/container/meal-orchestrator
[DockerPublishingBadge]: https://img.shields.io/github/actions/workflow/status/malpiszon/meal-orchestrator/release.yml?label=Docker%20Hub
[DockerPullsBadge]: https://badgen.net/docker/pulls/malpiszon/meal-orchestrator?icon=docker&label=Docker+Pulls&labelColor=black&color=green
[DockerSizeBadge]: https://badgen.net/docker/size/malpiszon/meal-orchestrator?icon=docker&label=Docker+Size&labelColor=black&color=green
[DockerLink]: https://hub.docker.com/r/malpiszon/meal-orchestrator
