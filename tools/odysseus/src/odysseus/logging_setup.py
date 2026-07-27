"""Structured logging for the daemon.

Output format (one line per record):

    <iso8601-utc>  <LEVEL>  <logger.name>  <event>  k1=v1 k2=v2 ...

For example::

    2026-04-19T12:34:56+00:00  INFO   odysseus.daemon  task_finished  \\
        task_id=2026-04-19_x worker=worker-1 exit_code=0

ISO-8601 UTC timestamp, level, logger name, event/message, then space-separated
``key=value`` pairs taken from ``extra={...}`` on the logger call. Values that
contain whitespace or quotes are wrapped in double quotes.

Launchd pipes the daemon's stdout/stderr into ``~/.odysseus/logs/daemon.out.log``
and ``daemon.err.log``; this formatter makes those files greppable
(``grep task_id=<id> daemon.out.log``) without moving to JSON yet.

``configure()`` is idempotent — safe to call more than once in the same process
(useful when a test suite reimports the CLI).
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone

# LogRecord attributes we never want to emit as extras.
_STANDARD_ATTRS = set(vars(logging.LogRecord("", 0, "", 0, "", (), None)).keys()) | {
    "message",
    "asctime",
}

_configured = False


class _StructuredFormatter(logging.Formatter):
    def formatTime(self, record, datefmt=None):  # noqa: ARG002
        return datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(timespec="seconds")

    def format(self, record: logging.LogRecord) -> str:
        head = "%s  %-5s  %s  %s" % (
            self.formatTime(record),
            record.levelname,
            record.name,
            record.getMessage(),
        )
        extras = {
            k: v
            for k, v in record.__dict__.items()
            if k not in _STANDARD_ATTRS and not k.startswith("_")
        }
        if extras:
            kv = " ".join(f"{k}={_fmt_val(v)}" for k, v in extras.items())
            head = f"{head}  {kv}"
        if record.exc_info:
            head = f"{head}\n{self.formatException(record.exc_info)}"
        return head


def _fmt_val(v: object) -> str:
    if v is None:
        return "-"
    s = str(v)
    if any(c in s for c in " \t\"'"):
        return '"' + s.replace('"', '\\"') + '"'
    return s


def configure(level: str = "INFO") -> None:
    """Install the structured formatter on the root logger. Idempotent."""
    global _configured
    if _configured:
        return
    _configured = True
    root = logging.getLogger()
    root.setLevel(level)
    # Replace any pre-existing handlers so our format is authoritative for this
    # process. Uvicorn installs its own later on `uvicorn.*` loggers, which is
    # fine — those propagate up to root and get formatted by us anyway.
    for h in list(root.handlers):
        root.removeHandler(h)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_StructuredFormatter())
    handler.setLevel(level)
    root.addHandler(handler)
