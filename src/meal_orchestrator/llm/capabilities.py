from __future__ import annotations

import json
import logging
from typing import Any

from meal_orchestrator.http import get_json
from meal_orchestrator.secrets import require_secret

logger = logging.getLogger(__name__)

_MODELS_API_URL = "https://openrouter.ai/api/v1/models"
_STRUCTURED_OUTPUT_PARAMETERS = {"response_format", "structured_outputs"}


class UnsupportedModelError(RuntimeError):
    """Raised when a configured model doesn't support structured JSON outputs on OpenRouter."""


def assert_structured_output_supported(
    model: str,
    *,
    fallback_models: list[str] | None = None,
    api_key: str | None = None,
    timeout_seconds: int = 30,
) -> None:
    """Fail fast if `model` or any `fallback_models` lack structured-output support.

    This only catches models that are flatly incapable; OpenRouter's routing can
    still select a provider that silently ignores response_format for a given
    request, which is why generate() also validates every actual response.
    """
    api_key = api_key if api_key is not None else require_secret("OPENROUTER_API_KEY")
    raw = get_json(
        _MODELS_API_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout_seconds=timeout_seconds,
    )
    data = json.loads(raw.decode("utf-8"))
    for candidate in (model, *(fallback_models or [])):
        _assert_model_supported(data, candidate)
    logger.info(
        "openrouter capability check passed: model=%s fallback_models=%s",
        model,
        fallback_models or [],
    )


def _assert_model_supported(data: Any, model: str) -> None:
    entry = _find_model(data, model)
    if entry is None:
        raise UnsupportedModelError(f"model not found in OpenRouter model list: {model}")
    supported = set(entry.get("supported_parameters") or [])
    if not (_STRUCTURED_OUTPUT_PARAMETERS & supported):
        raise UnsupportedModelError(
            f"model does not support structured outputs on OpenRouter: {model} "
            f"(supported_parameters={sorted(supported)})"
        )


def _find_model(data: Any, model: str) -> dict[str, Any] | None:
    models = data.get("data") if isinstance(data, dict) else None
    if not isinstance(models, list):
        return None
    for entry in models:
        if isinstance(entry, dict) and entry.get("id") == model:
            return entry
    return None
