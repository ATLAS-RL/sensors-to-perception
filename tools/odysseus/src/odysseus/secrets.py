"""Secret-placeholder resolution for task commands.

Substitutes ``{{secret:NAME}}`` markers in ``Task.command`` at dispatch time,
immediately before the SSH argv is constructed. The stored YAML never sees a
resolved value — the placeholder form persists on disk so logs and the web
UI don't leak credentials.

Resolution order for each ``NAME``:

  1. ``os.environ[NAME]`` — already populated by ``config._load_env`` from
     ``ODYSSEUS_HOME/.env`` (via python-dotenv).
  2. macOS Keychain entry ``odysseus-NAME`` for the current user, via
     ``security find-generic-password``.

A missing secret raises :class:`MissingSecretError`; the daemon catches this
and abandons the task with ``failure_reason = "unresolved secret: ..."`` so
it goes straight to failed/ instead of looping under retry.
"""

from __future__ import annotations

import getpass
import os
import re
import subprocess
from dataclasses import dataclass

_PLACEHOLDER_RE = re.compile(r"\{\{secret:([A-Za-z0-9_\-]+)\}\}")
_KEYCHAIN_SERVICE_PREFIX = "odysseus-"
_KEYCHAIN_TIMEOUT_S = 3.0


class MissingSecretError(Exception):
    """Raised when one or more ``{{secret:NAME}}`` placeholders cannot be
    resolved against the environment or the macOS Keychain."""

    def __init__(self, names: list[str]) -> None:
        super().__init__("unresolved secret(s): " + ", ".join(sorted(set(names))))
        self.names = list(names)


@dataclass
class _Resolution:
    name: str
    value: str | None
    source: str  # "env" | "keychain" | "missing"


def _from_env(name: str) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else None


def _from_keychain(name: str, *, user: str | None = None) -> str | None:
    """Shell out to ``security`` to fetch a generic-password entry.

    Returns ``None`` on any non-zero exit (entry missing, locked keychain,
    non-macOS host). Never raises.
    """
    account = user or getpass.getuser()
    service = f"{_KEYCHAIN_SERVICE_PREFIX}{name}"
    try:
        proc = subprocess.run(
            ["security", "find-generic-password", "-a", account, "-s", service, "-w"],
            capture_output=True,
            text=True,
            timeout=_KEYCHAIN_TIMEOUT_S,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    value = (proc.stdout or "").rstrip("\n")
    return value or None


def resolve(name: str) -> _Resolution:
    """Return a :class:`_Resolution` for ``name``, trying env then keychain."""
    value = _from_env(name)
    if value is not None:
        return _Resolution(name=name, value=value, source="env")
    value = _from_keychain(name)
    if value is not None:
        return _Resolution(name=name, value=value, source="keychain")
    return _Resolution(name=name, value=None, source="missing")


def substitute(command: str) -> str:
    """Return ``command`` with every ``{{secret:NAME}}`` replaced by its value.

    Raises :class:`MissingSecretError` listing every unresolved name (rather
    than failing on the first one) so the operator sees the full scope in a
    single log line.
    """
    missing: list[str] = []
    resolutions: dict[str, str] = {}
    for m in _PLACEHOLDER_RE.finditer(command):
        name = m.group(1)
        if name in resolutions:
            continue
        r = resolve(name)
        if r.value is None:
            missing.append(name)
        else:
            resolutions[name] = r.value
    if missing:
        raise MissingSecretError(missing)

    def _sub(m: re.Match[str]) -> str:
        return resolutions[m.group(1)]

    return _PLACEHOLDER_RE.sub(_sub, command)


def placeholders(command: str) -> list[str]:
    """Return the list of placeholder names mentioned in ``command`` (in
    source order, with duplicates). Public helper for tests and tooling."""
    return [m.group(1) for m in _PLACEHOLDER_RE.finditer(command)]


__all__ = [
    "MissingSecretError",
    "placeholders",
    "resolve",
    "substitute",
]
