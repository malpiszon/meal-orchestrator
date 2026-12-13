"""Secret lookup: a mounted file first, the environment variable as fallback.

A secret named ``OPENROUTER_API_KEY`` is read from ``<secrets dir>/openrouter_api_key``
(the name lower-cased) when that file exists, else from the ``OPENROUTER_API_KEY``
environment variable. The secrets dir is ``$MEAL_ORCHESTRATOR_SECRETS_DIR``, default
``/run/secrets``. Values read from files are never copied into ``os.environ``.
"""

from __future__ import annotations

import os
from pathlib import Path

SECRETS_DIR_ENV = "MEAL_ORCHESTRATOR_SECRETS_DIR"
DEFAULT_SECRETS_DIR = "/run/secrets"


class MissingSecretError(KeyError):
    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.name = name

    def __str__(self) -> str:
        return f"secret {self.name} is not set (no file in the secrets dir, no env var)"


def secret_file_path(name: str) -> Path:
    return Path(os.environ.get(SECRETS_DIR_ENV, DEFAULT_SECRETS_DIR)) / name.lower()


def get_secret(name: str) -> str | None:
    """Return the secret's value, or None if it isn't set.

    An existing file wins, even when empty (then the secret is unset, without falling
    back to the environment). A file that exists but can't be read raises OSError, so a
    broken mount fails loudly instead of being masked by an env var.
    """
    path = secret_file_path(name)
    if path.is_file():
        value = path.read_text(encoding="utf-8").strip()
    else:
        value = os.environ.get(name)
    return value or None


def require_secret(name: str) -> str:
    value = get_secret(name)
    if value is None:
        raise MissingSecretError(name)
    return value
