"""Email notifications for odysseus events.

Sends email via the Resend HTTP API using the already-vendored ``httpx``. All
paths are fire-and-forget: a failure to notify must never break the daemon
tick. Errors are logged at WARNING and swallowed.

Event kinds:
  * ``campaign_completed``  — every task in a campaign has reached done/ or failed/
  * ``task_abandoned``      — a task exhausted max_task_attempts
  * ``worker_down``         — a worker has been unreachable for down_after_fails probes
  * ``daemon_error``        — an unhandled exception escaped daemon.tick()
  * ``thermal_eviction``    — a running task was shed for active thermal relief

The module owns no state of its own; campaign-completion de-duplication and
tick-error rate-limiting live on ``Daemon``.
"""

from __future__ import annotations

import asyncio
import html as _html
import logging
import threading
from dataclasses import dataclass
from typing import Any, Literal

import httpx

from .config import NotificationsConfig

logger = logging.getLogger("odysseus.notifications")

EventKind = Literal[
    "campaign_completed",
    "task_abandoned",
    "worker_down",
    "daemon_error",
    "drain_completed",
    "disk_quota_warning",
    "thermal_eviction",
]

_RESEND_URL = "https://api.resend.com/emails"
_SEND_TIMEOUT_S = 10.0


@dataclass
class Email:
    subject: str
    text: str
    html: str


# --- public surface ---------------------------------------------------------


def dispatch(event: EventKind, payload: dict[str, Any], cfg: NotificationsConfig) -> None:
    """Render and send an event notification in a background thread.

    No-ops silently when notifications are disabled, the event toggle is off,
    or we're missing an API key / recipients. Any HTTP or rendering failure
    is logged and swallowed — the caller never sees an exception.
    """
    if not cfg.ready():
        return
    if not cfg.event_enabled(event):
        return
    try:
        email = _render(event, payload, cfg)
    except Exception:
        logger.exception("notification_render_failed", extra={"event": event})
        return

    def _run() -> None:
        try:
            asyncio.run(_send_email(email, cfg))
        except Exception:
            logger.exception("notification_send_failed", extra={"event": event})

    threading.Thread(target=_run, name=f"odysseus-notify-{event}", daemon=True).start()


# --- rendering --------------------------------------------------------------


def _render(event: EventKind, payload: dict[str, Any], cfg: NotificationsConfig) -> Email:
    if event == "campaign_completed":
        return _render_campaign_completed(payload, cfg)
    if event == "task_abandoned":
        return _render_task_abandoned(payload, cfg)
    if event == "worker_down":
        return _render_worker_down(payload, cfg)
    if event == "daemon_error":
        return _render_daemon_error(payload, cfg)
    if event == "drain_completed":
        return _render_drain_completed(payload, cfg)
    if event == "disk_quota_warning":
        return _render_disk_quota_warning(payload, cfg)
    if event == "thermal_eviction":
        return _render_thermal_eviction(payload, cfg)
    raise ValueError(f"unknown event: {event}")


def _dashboard_link(cfg: NotificationsConfig, query: str = "") -> str:
    base = cfg.dashboard_url.rstrip("/")
    return f"{base}/?{query}" if query else f"{base}/"


def _render_campaign_completed(payload: dict[str, Any], cfg: NotificationsConfig) -> Email:
    campaign = str(payload.get("campaign_id") or "(uncategorized)")
    project = str(payload.get("project") or "—")
    done = int(payload.get("done") or 0)
    failed = int(payload.get("failed") or 0)
    total = done + failed
    duration = _fmt_duration(payload.get("duration_s"))
    status_word = "completed" if failed == 0 else "completed with failures"
    subject = f"[odysseus] campaign {campaign} {status_word} ({done}/{total} ok)"

    link = _dashboard_link(cfg, f"campaign={campaign}")
    text = (
        f"Campaign: {campaign}\n"
        f"Project : {project}\n"
        f"Tasks   : {done} done / {failed} failed / {total} total\n"
        f"Duration: {duration}\n"
        f"\nDashboard: {link}\n"
    )
    rows = "".join(
        f"<tr><td><b>{k}</b></td><td>{_html.escape(str(v))}</td></tr>"
        for k, v in [
            ("Campaign", campaign),
            ("Project", project),
            ("Done", done),
            ("Failed", failed),
            ("Total", total),
            ("Duration", duration),
        ]
    )
    html = (
        f"<h2>{_html.escape(subject)}</h2>"
        f"<table>{rows}</table>"
        f'<p><a href="{_html.escape(link)}">Open dashboard</a></p>'
    )
    return Email(subject=subject, text=text, html=html)


def _render_task_abandoned(payload: dict[str, Any], cfg: NotificationsConfig) -> Email:
    tid = str(payload.get("task_id") or "?")
    project = str(payload.get("project") or "—")
    attempts = payload.get("attempts", "?")
    reason = str(payload.get("reason") or "")
    subject = f"[odysseus] task abandoned: {tid}"
    link = _dashboard_link(cfg) + f"tasks/{tid}"
    text = (
        f"Task    : {tid}\n"
        f"Project : {project}\n"
        f"Attempts: {attempts}\n"
        f"Reason  : {reason}\n"
        f"\nDetails: {link}\n"
    )
    html = (
        f"<h2>{_html.escape(subject)}</h2>"
        f"<pre>{_html.escape(text)}</pre>"
        f'<p><a href="{_html.escape(link)}">Open task</a></p>'
    )
    return Email(subject=subject, text=text, html=html)


def _render_worker_down(payload: dict[str, Any], cfg: NotificationsConfig) -> Email:
    worker = str(payload.get("worker") or "?")
    failed_probes = payload.get("failed_probes", "?")
    subject = f"[odysseus] worker DOWN: {worker}"
    link = _dashboard_link(cfg)
    text = (
        f"Worker        : {worker}\n" f"Failed probes : {failed_probes}\n" f"\nDashboard: {link}\n"
    )
    html = (
        f"<h2>{_html.escape(subject)}</h2>"
        f"<pre>{_html.escape(text)}</pre>"
        f'<p><a href="{_html.escape(link)}">Open dashboard</a></p>'
    )
    return Email(subject=subject, text=text, html=html)


def _render_drain_completed(payload: dict[str, Any], cfg: NotificationsConfig) -> Email:
    done = int(payload.get("done") or 0)
    failed = int(payload.get("failed") or 0)
    subject = f"[odysseus] drain complete ({done} done / {failed} failed overall)"
    link = _dashboard_link(cfg)
    text = (
        "Drain complete — queued and running are both empty.\n"
        f"Queue totals: {done} done / {failed} failed.\n"
        f"\nDashboard: {link}\n"
    )
    html = (
        f"<h2>{_html.escape(subject)}</h2>"
        f"<pre>{_html.escape(text)}</pre>"
        f'<p><a href="{_html.escape(link)}">Open dashboard</a></p>'
    )
    return Email(subject=subject, text=text, html=html)


def _render_disk_quota_warning(payload: dict[str, Any], cfg: NotificationsConfig) -> Email:
    tid = str(payload.get("task_id") or "?")
    worker = str(payload.get("worker") or "?")
    project = str(payload.get("project") or "—")
    bytes_used = int(payload.get("bytes") or 0)
    soft_gb = payload.get("soft_gb")
    hard_gb = payload.get("hard_gb")
    used_gb = bytes_used / 1_000_000_000
    subject = f"[odysseus] disk quota soft warn: {tid} ({used_gb:.1f}GB)"
    link = _dashboard_link(cfg) + f"tasks/{tid}"
    text = (
        f"Task    : {tid}\n"
        f"Project : {project}\n"
        f"Worker  : {worker}\n"
        f"Used    : {used_gb:.2f} GB (soft={soft_gb}, hard={hard_gb})\n"
        f"\nDetails: {link}\n"
    )
    html = (
        f"<h2>{_html.escape(subject)}</h2>"
        f"<pre>{_html.escape(text)}</pre>"
        f'<p><a href="{_html.escape(link)}">Open task</a></p>'
    )
    return Email(subject=subject, text=text, html=html)


def _render_thermal_eviction(payload: dict[str, Any], cfg: NotificationsConfig) -> Email:
    tid = str(payload.get("task_id") or "?")
    project = str(payload.get("project") or "—")
    worker = str(payload.get("worker") or "?")
    reason = str(payload.get("reason") or "")
    cpu_temp = payload.get("cpu_temp")
    gpu_temp = payload.get("gpu_temp")
    subject = f"[odysseus] thermal eviction: {tid} on {worker}"
    link = _dashboard_link(cfg) + f"tasks/{tid}"
    text = (
        f"Task    : {tid}\n"
        f"Project : {project}\n"
        f"Worker  : {worker}\n"
        f"Reason  : {reason}\n"
        f"CPU temp: {cpu_temp}\n"
        f"GPU temp: {gpu_temp}\n"
        "\nThe task was SIGTERM'd and requeued; it resumes from its last "
        "checkpoint when re-admitted.\n"
        f"\nDetails: {link}\n"
    )
    html = (
        f"<h2>{_html.escape(subject)}</h2>"
        f"<pre>{_html.escape(text)}</pre>"
        f'<p><a href="{_html.escape(link)}">Open task</a></p>'
    )
    return Email(subject=subject, text=text, html=html)


def _render_daemon_error(payload: dict[str, Any], cfg: NotificationsConfig) -> Email:
    traceback_text = str(payload.get("traceback") or "(no traceback)")
    subject = "[odysseus] daemon tick error"
    text = f"An unhandled exception escaped Daemon.tick():\n\n{traceback_text}"
    html = f"<h2>{_html.escape(subject)}</h2><pre>{_html.escape(traceback_text)}</pre>"
    return Email(subject=subject, text=text, html=html)


def _fmt_duration(seconds: Any) -> str:
    try:
        s = float(seconds)
    except (TypeError, ValueError):
        return "—"
    if s < 60:
        return f"{s:.0f}s"
    if s < 3600:
        return f"{s / 60:.1f}m"
    return f"{s / 3600:.2f}h"


# --- transport --------------------------------------------------------------


async def _send_email(email: Email, cfg: NotificationsConfig) -> None:
    """POST the Resend payload. Raises on transport/API errors (caller logs)."""
    headers = {
        "Authorization": f"Bearer {cfg.resend_api_key}",
        "Content-Type": "application/json",
    }
    body = {
        "from": cfg.from_address,
        "to": list(cfg.recipients),
        "subject": email.subject,
        "text": email.text,
        "html": email.html,
    }
    async with httpx.AsyncClient(timeout=_SEND_TIMEOUT_S) as client:
        resp = await client.post(_RESEND_URL, headers=headers, json=body)
        resp.raise_for_status()
    logger.info(
        "notification_sent",
        extra={"subject": email.subject, "recipients": len(cfg.recipients)},
    )
