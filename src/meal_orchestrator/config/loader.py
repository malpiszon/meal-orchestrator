from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml

from meal_orchestrator.config.models import (
    AUTO_ROUTER_COST_TIERS,
    AUTO_ROUTER_MODEL,
    REASONING_EFFORTS,
    AppConfig,
    ArtifactConfig,
    AutoRouterConfig,
    BatchConfig,
    DeliveryConfig,
    LlmConfig,
    MoWebDeliveryConfig,
    RuntimeConfig,
    UserConfig,
)
from meal_orchestrator.domain import PurchasedMeal
from meal_orchestrator.secrets import is_valid_secret_name


class ConfigError(ValueError):
    pass


def load_app_config(path: Path) -> AppConfig:
    data = _load_yaml(path)
    llm_model = _required(data, "llm", "model")
    batch = _parse_batch(data)
    fallback_models = _parse_fallback_models(_optional(data, "llm", "fallback_models"), llm_model)
    if batch.enabled and llm_model == AUTO_ROUTER_MODEL and not fallback_models:
        raise ConfigError(
            f"llm.batch.enabled with llm.model {AUTO_ROUTER_MODEL!r} requires "
            "llm.fallback_models: OpenRouter's batch API needs a concrete model with a "
            ":batch endpoint, so the batch is submitted with the fallback models"
        )
    return AppConfig(
        runtime=RuntimeConfig(
            timezone=_required(data, "runtime", "timezone"),
            max_concurrent_users=_parse_max_concurrent_users(
                _optional(data, "runtime", "max_concurrent_users")
            ),
        ),
        llm=LlmConfig(
            provider=_required(data, "llm", "provider"),
            model=llm_model,
            timeout_seconds=int(_required(data, "llm", "timeout_seconds")),
            max_retries=int(_required(data, "llm", "max_retries")),
            dry_run_model=_optional(data, "llm", "dry_run_model"),
            fallback_models=fallback_models,
            batch=batch,
            auto_router=_parse_auto_router(_optional(data, "llm", "auto_router")),
            reasoning_effort=_parse_reasoning_effort(_optional(data, "llm", "reasoning_effort")),
        ),
        default_provider=_required(data, "providers", "default"),
        delivery=DeliveryConfig(
            email_from=_required(data, "delivery", "email_from"),
            operational_discord_webhook_env=_secret_name(
                _optional(data, "delivery", "operational_discord_webhook_env"),
                "delivery.operational_discord_webhook_env",
            ),
            mo_web=_parse_mo_web(_optional(data, "delivery", "mo_web")),
        ),
        artifacts=_parse_artifacts(data),
    )


def _parse_fallback_models(raw: Any, model: str) -> list[str]:
    if raw is None:
        return []
    if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
        raise ConfigError("llm.fallback_models must be a list of strings")
    if model in raw:
        raise ConfigError(f"llm.fallback_models must not include the primary model: {model}")
    return raw


def _parse_auto_router(raw: Any) -> AutoRouterConfig:
    if raw is None:
        return AutoRouterConfig()
    if not isinstance(raw, dict):
        raise ConfigError("llm.auto_router must be a mapping")
    cost_tier = raw.get("cost_tier")
    if cost_tier is not None and cost_tier not in AUTO_ROUTER_COST_TIERS:
        raise ConfigError(
            f"llm.auto_router.cost_tier must be one of: {', '.join(AUTO_ROUTER_COST_TIERS)}"
        )
    allowed_models = raw.get("allowed_models", [])
    if not isinstance(allowed_models, list) or not all(
        isinstance(item, str) for item in allowed_models
    ):
        raise ConfigError("llm.auto_router.allowed_models must be a list of strings")
    return AutoRouterConfig(cost_tier=cost_tier, allowed_models=allowed_models)


def _parse_reasoning_effort(raw: Any) -> str | None:
    if raw is not None and raw not in REASONING_EFFORTS:
        raise ConfigError(f"llm.reasoning_effort must be one of: {', '.join(REASONING_EFFORTS)}")
    return raw


def _parse_max_concurrent_users(raw: Any) -> int:
    if raw is None:
        return RuntimeConfig.max_concurrent_users
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        raise ConfigError("runtime.max_concurrent_users must be a positive integer")
    return raw


def _parse_batch(data: dict[str, Any]) -> BatchConfig:
    raw = data.get("llm", {}).get("batch") if isinstance(data.get("llm"), dict) else None
    if raw is None:
        return BatchConfig()
    if not isinstance(raw, dict):
        raise ConfigError("llm.batch must be a mapping")
    defaults = BatchConfig()
    enabled = raw.get("enabled", defaults.enabled)
    if not isinstance(enabled, bool):
        raise ConfigError("llm.batch.enabled must be a boolean")
    state_dir_raw = raw.get("state_dir")
    if enabled and state_dir_raw is None:
        raise ConfigError("llm.batch.state_dir is required when llm.batch.enabled is true")
    state_dir = Path(str(state_dir_raw)) if state_dir_raw is not None else None
    initial_check_delay_seconds = _non_negative_int(
        raw.get("initial_check_delay_seconds", defaults.initial_check_delay_seconds),
        "llm.batch.initial_check_delay_seconds",
    )
    initial_poll_interval_seconds = _positive_int(
        raw.get("initial_poll_interval_seconds", defaults.initial_poll_interval_seconds),
        "llm.batch.initial_poll_interval_seconds",
    )
    max_poll_interval_seconds = _positive_int(
        raw.get("max_poll_interval_seconds", defaults.max_poll_interval_seconds),
        "llm.batch.max_poll_interval_seconds",
    )
    if initial_poll_interval_seconds > max_poll_interval_seconds:
        raise ConfigError(
            "llm.batch.initial_poll_interval_seconds must not exceed "
            "llm.batch.max_poll_interval_seconds"
        )
    return BatchConfig(
        enabled=enabled,
        state_dir=state_dir,
        initial_check_delay_seconds=initial_check_delay_seconds,
        initial_poll_interval_seconds=initial_poll_interval_seconds,
        max_poll_interval_seconds=max_poll_interval_seconds,
        max_wait_hours=_positive_int(
            raw.get("max_wait_hours", defaults.max_wait_hours), "llm.batch.max_wait_hours"
        ),
    )


def _positive_int(value: Any, field_name: str) -> int:
    return _int_at_least(value, field_name, minimum=1)


def _non_negative_int(value: Any, field_name: str) -> int:
    return _int_at_least(value, field_name, minimum=0)


def _int_at_least(value: Any, field_name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        kind = "positive" if minimum == 1 else "non-negative"
        raise ConfigError(f"{field_name} must be a {kind} integer")
    return value


def _parse_artifacts(data: dict[str, Any]) -> ArtifactConfig | None:
    raw = data.get("artifacts")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ConfigError("artifacts must be a mapping")
    enabled = raw.get("enabled")
    if not isinstance(enabled, bool):
        raise ConfigError("artifacts.enabled must be a boolean")
    if not enabled:
        return None
    path_raw = raw.get("path")
    if path_raw is None:
        raise ConfigError("artifacts.path is required when artifacts are enabled")
    retention_days = raw.get("retention_days")
    if not isinstance(retention_days, int) or retention_days < 1:
        raise ConfigError("artifacts.retention_days must be a positive integer")
    max_runs = raw.get("max_runs")
    if not isinstance(max_runs, int) or max_runs < 1:
        raise ConfigError("artifacts.max_runs must be a positive integer")
    return ArtifactConfig(
        path=Path(str(path_raw)),
        retention_days=retention_days,
        max_runs=max_runs,
    )


# Hosts allowed over plain http: the mo-web dev server, reached directly or from Docker.
_MO_WEB_HTTP_HOSTS = {"localhost", "127.0.0.1", "host.docker.internal"}


def _parse_mo_web(raw: Any) -> MoWebDeliveryConfig | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ConfigError("delivery.mo_web must be a mapping")
    enabled = raw.get("enabled")
    if not isinstance(enabled, bool):
        raise ConfigError("delivery.mo_web.enabled must be a boolean")
    if not enabled:
        return None
    url = raw.get("url")
    if not isinstance(url, str) or not url:
        raise ConfigError("delivery.mo_web.url is required when delivery.mo_web is enabled")
    parsed = urlparse(url)
    if not (
        parsed.scheme == "https"
        or (parsed.scheme == "http" and parsed.hostname in _MO_WEB_HTTP_HOSTS)
    ):
        raise ConfigError(
            "delivery.mo_web.url must use https:// (http:// is allowed only for "
            f"{', '.join(sorted(_MO_WEB_HTTP_HOSTS))})"
        )
    token_env = raw.get("token_env")
    if not isinstance(token_env, str) or not token_env:
        raise ConfigError(
            "delivery.mo_web.token_env is required when delivery.mo_web is enabled"
        )
    return MoWebDeliveryConfig(
        url=url,
        token_env=_secret_name(token_env, "delivery.mo_web.token_env"),
        timeout_seconds=_positive_int(
            raw.get("timeout_seconds", MoWebDeliveryConfig.timeout_seconds),
            "delivery.mo_web.timeout_seconds",
        ),
    )


def load_users_config(path: Path) -> list[UserConfig]:
    data = _load_yaml(path)
    users = data.get("users")
    if not isinstance(users, list):
        raise ConfigError("users.yaml must contain a users list")

    parsed_users = [_parse_user(raw_user) for raw_user in users]
    user_ids = [user.id for user in parsed_users]
    duplicate_ids = {user_id for user_id in user_ids if user_ids.count(user_id) > 1}
    if duplicate_ids:
        raise ConfigError(f"duplicate user ids: {', '.join(sorted(duplicate_ids))}")
    return parsed_users


def _parse_user(raw_user: dict[str, Any]) -> UserConfig:
    purchased_meals = raw_user.get("purchased_meals")
    if not isinstance(purchased_meals, list) or not purchased_meals:
        raise ConfigError(f"user {raw_user.get('id', '<unknown>')} must define purchased_meals")

    return UserConfig(
        id=str(_field(raw_user, "id")),
        enabled=_parse_bool(_field(raw_user, "enabled"), "enabled"),
        provider=str(_field(raw_user, "provider")),
        provider_offering_id=_parse_offering_id(_field(raw_user, "provider_offering_id")),
        email=str(_field(raw_user, "email")),
        discord_user_id=_discord_user_id(
            raw_user.get("discord_user_id"),
            f"users[{raw_user.get('id', '<unknown>')}].discord_user_id",
        ),
        discord_webhook_env=_secret_name(
            raw_user.get("discord_webhook_env"),
            f"users[{raw_user.get('id', '<unknown>')}].discord_webhook_env",
        ),
        prompt_file=Path(_field(raw_user, "prompt_file")),
        purchased_meals=[
            PurchasedMeal(type=str(_field(meal, "type")), size=str(_field(meal, "size")))
            for meal in purchased_meals
        ],
    )


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as file:
            data = yaml.safe_load(file) or {}
    except FileNotFoundError as exc:
        raise ConfigError(f"configuration file not found: {path}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"configuration file must contain a mapping: {path}")
    return data


def _required(data: dict[str, Any], section: str, key: str) -> Any:
    section_data = data.get(section)
    value = section_data.get(key) if isinstance(section_data, dict) else None
    if value is None:
        raise ConfigError(f"missing required configuration value: {section}.{key}")
    return value


def _secret_name(value: Any, field_name: str) -> str | None:
    """A configured secret name; empty or absent means the feature is off."""
    if value is None or value == "":
        return value
    name = str(value)
    if not is_valid_secret_name(name):
        raise ConfigError(f"{field_name} must contain only letters, digits and _: {name!r}")
    return name


def _discord_user_id(value: Any, field_name: str) -> str | None:
    """A numeric Discord id; empty or absent means the user gets no Discord messages."""
    if value is None or value == "":
        return None
    user_id = str(value)
    if not (user_id.isascii() and user_id.isdigit()):
        raise ConfigError(f"{field_name} must be a numeric Discord id: {user_id!r}")
    return user_id


def _optional(data: dict[str, Any], section: str, key: str) -> Any:
    section_data = data.get(section)
    if not isinstance(section_data, dict):
        return None
    return section_data.get(key)


def _field(data: dict[str, Any], key: str) -> Any:
    value = data.get(key)
    if value is None:
        raise ConfigError(f"missing required user field: {key}")
    return value


def _parse_offering_id(value: Any) -> int | str:
    if isinstance(value, bool):
        raise ConfigError("provider_offering_id must be an integer or string")
    if isinstance(value, int | str):
        return value
    raise ConfigError("provider_offering_id must be an integer or string")


def _parse_bool(value: Any, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    raise ConfigError(f"{field_name} must be a boolean")
