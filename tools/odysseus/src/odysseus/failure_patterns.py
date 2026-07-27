"""Detect campaigns where N+ tasks share the same ``last_error`` signature.

Cheap aggregator: scans ``failed/`` once per call, groups by ``Task.campaign``
and ``last_error[:prefix_len]``, and emits an :class:`Alert` per group with
``count >= threshold``. The daemon writes alerts to
``~/.odysseus/alerts/<campaign_id>.yaml`` so the web UI can render them
lazily without round-tripping through the daemon.

Same pattern as the existing ``PAUSED`` / ``DRAINING`` flag files: one
file per active alert, no daemon ↔ web RPC, atomic by virtue of being
single-writer (the daemon).
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from .models import Task

logger = logging.getLogger("odysseus.failure_patterns")

ALERTS_DIR_NAME = "alerts"
DEFAULT_THRESHOLD = 3
DEFAULT_PREFIX_LEN = 80


@dataclass
class Alert:
    """One detected error-pattern in a campaign.

    ``error_signature`` is the leading slice of ``last_error`` used as the
    grouping key — short enough to dedupe near-duplicates that differ only
    in trailing details (paths, line numbers).
    """

    campaign_id: str
    error_signature: str
    count: int
    first_seen: str  # ISO timestamp from the earliest task's finished_at
    last_seen: str
    sample_task_ids: list[str] = field(default_factory=list)
    project: str = ""


def detect(
    failed_tasks: list[Task],
    *,
    threshold: int = DEFAULT_THRESHOLD,
    prefix_len: int = DEFAULT_PREFIX_LEN,
) -> list[Alert]:
    """Group failed tasks by (campaign, error_signature) and emit alerts.

    ``failed_tasks`` is expected to be the contents of the failed/
    directory plus optionally the relevant slice of the archive. Tasks
    without a campaign or without ``last_error`` are skipped — they
    can't form a pattern signal worth surfacing.
    """
    if threshold < 2:
        threshold = 2  # a "pattern" of one isn't a pattern

    groups: dict[tuple[str, str], list[Task]] = {}
    for t in failed_tasks:
        camp = t.campaign
        if not camp or not t.last_error:
            continue
        sig = t.last_error[:prefix_len]
        groups.setdefault((camp, sig), []).append(t)

    alerts: list[Alert] = []
    for (camp, sig), tasks in groups.items():
        if len(tasks) < threshold:
            continue
        finished = [t.finished_at for t in tasks if t.finished_at]
        finished.sort()
        alerts.append(
            Alert(
                campaign_id=camp,
                error_signature=sig,
                count=len(tasks),
                first_seen=finished[0] if finished else "",
                last_seen=finished[-1] if finished else "",
                sample_task_ids=[t.id for t in tasks[:5]],
                project=tasks[0].project,
            )
        )
    # Sort: highest count first, then by recency (last_seen desc).
    alerts.sort(key=lambda a: (-a.count, a.last_seen), reverse=False)
    alerts.sort(key=lambda a: (-a.count, a.last_seen))
    return alerts


def alerts_dir(home: Path) -> Path:
    return home / ALERTS_DIR_NAME


def write_alerts(home: Path, alerts: list[Alert]) -> None:
    """Replace the alerts directory contents with one YAML per alert.

    Alerts that are no longer present (count fell below threshold, e.g.,
    after a cancel-rest-of-campaign action removed the queued tail) get
    their files deleted.
    """
    d = alerts_dir(home)
    d.mkdir(parents=True, exist_ok=True)
    seen_keys: set[str] = set()
    for a in alerts:
        key = _alert_filename(a)
        seen_keys.add(key)
        path = d / key
        try:
            path.write_text(yaml.safe_dump(asdict(a), sort_keys=False))
        except OSError:
            logger.exception("alert_write_failed", extra={"path": str(path)})
    for existing in d.glob("*.yaml"):
        if existing.name not in seen_keys:
            existing.unlink(missing_ok=True)


def read_alerts(home: Path) -> list[Alert]:
    """Load all currently-active alerts from disk. Used by the web UI."""
    d = alerts_dir(home)
    if not d.exists():
        return []
    out: list[Alert] = []
    for p in sorted(d.glob("*.yaml")):
        try:
            data = yaml.safe_load(p.read_text()) or {}
            out.append(Alert(**data))
        except Exception:
            continue
    out.sort(key=lambda a: -a.count)
    return out


def _alert_filename(alert: Alert) -> str:
    """Stable per-alert filename: ``<campaign>__<sigprefix>.yaml``."""
    safe_sig = "".join(c if c.isalnum() else "_" for c in alert.error_signature[:32])
    safe_camp = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in alert.campaign_id)
    return f"{safe_camp}__{safe_sig}.yaml"
