"""Secret lookup: a mounted file first, the environment variable as fallback.

A secret named ``OPENROUTER_API_KEY`` is read from ``<secrets dir>/openrouter_api_key``
(the name lower-cased) when that file exists, else from the ``OPENROUTER_API_KEY``
environment variable. The secrets dir is ``$MEAL_ORCHESTRATOR_SECRETS_DIR``, default
``/run/secrets``. Values read from files are never copied into ``os.environ``.

Two entry points, for the two kinds of caller:
- ``get_secret`` for optional features: an unreadable file logs a warning and the
  secret counts as unset, so a best-effort feature switches off instead of failing
  the run.
- ``require_secret`` for secrets the caller can't work without: a missing secret
  raises ``MissingSecretError``, an unreadable file ``UnreadableSecretError``.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

logger = logging.getLogger(__name__)

SECRETS_DIR_ENV = "MEAL_ORCHESTRATOR_SECRETS_DIR"
DEFAULT_SECRETS_DIR = "/run/secrets"

_NAME_PATTERN = re.compile(r"[A-Za-z0-9_]+")


class SecretError(Exception):
    """Base for secret lookup failures. Messages name the secret, never its value."""

    def __init__(self, name: str, message: str) -> None:
        super().__init__(message)
        self.name = name


class MissingSecretError(SecretError):
    def __init__(self, name: str) -> None:
        super().__init__(name, f"secret {name} is not set (no file in the secrets dir, no env var)")


class UnreadableSecretError(SecretError):
    """A secret file exists but can't be read. The message never holds the value:
    only the error type, since e.g. a UnicodeDecodeError's text quotes a byte of it."""

    def __init__(self, name: str, path: Path, cause: Exception) -> None:
        super().__init__(name, f"secret {name}: cannot read {path} ({type(cause).__name__})")
        self.path = path


class InvalidSecretError(SecretError):
    """A secret's value holds a control character, e.g. a line break inside it. Checked
    here because the HTTP header and URL checks would quote the whole value in their
    error message."""

    def __init__(self, name: str, source: str) -> None:
        super().__init__(name, f"secret {name} from {source} contains a control character")


def is_valid_secret_name(name: str) -> bool:
    """Letters, digits and _ only, so a name can't point outside the secrets dir."""
    return _NAME_PATTERN.fullmatch(name) is not None


def _secret_file_path(name: str) -> Path:
    if not is_valid_secret_name(name):
        raise ValueError(f"invalid secret name {name!r}: use only letters, digits and _")
    # `or`, not a get() default: an empty value would make the path relative to the cwd.
    secrets_dir = os.environ.get(SECRETS_DIR_ENV) or DEFAULT_SECRETS_DIR
    return Path(secrets_dir) / name.lower()


def _read_secret(name: str) -> str | None:
    """The secret's value, or None if unset. An existing file wins, even when empty
    (then unset, without falling back to the environment)."""
    path = _secret_file_path(name)
    try:
        value = path.read_text(encoding="utf-8").strip()
        source = str(path)
    except FileNotFoundError:
        value = os.environ.get(name)
        source = "the environment"
    except (OSError, UnicodeDecodeError) as exc:
        # `from None`: a chained cause would put e.g. a UnicodeDecodeError's text,
        # which quotes a byte of the secret, into logged tracebacks.
        raise UnreadableSecretError(name, path, exc) from None
    if value and not value.isprintable():
        raise InvalidSecretError(name, source)
    return value or None


def get_secret(name: str) -> str | None:
    """For optional features: None when unset, unreadable or invalid."""
    try:
        return _read_secret(name)
    except (UnreadableSecretError, InvalidSecretError) as exc:
        logger.warning("%s; treating it as not set", exc)
        return None


def require_secret(name: str) -> str:
    """For secrets the caller can't work without: raises instead of returning None."""
    value = _read_secret(name)
    if value is None:
        raise MissingSecretError(name)
    return value
