"""Pull per-task progress (step / total / runtime) from the WandB API.

The supervisor's ``_monitor`` loop calls :func:`fetch_progress` once per
``daemon.wandb_poll_interval_s`` for each running task whose project
declares a ``progress`` block (see :mod:`odysseus.config`). The result is
mirrored onto the task YAML via ``Queue.update_task`` and rendered as the
percent-bar + ETA columns on the running view.

Robustness contract: every public function returns ``None`` rather than
raising. A slow or unreachable WandB API must never block the supervisor
loop or trip cancel-detection. Auth comes from ``WANDB_API_KEY`` in the
process environment (loaded from ``~/.odysseus/.env`` by
:func:`odysseus.config._load_env` at daemon startup; supervisors inherit
the env via ``start_new_session=True`` subprocess spawn).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Mapping

logger = logging.getLogger("odysseus.wandb_progress")

_WANDB_RUN_URL_RE = re.compile(
    r"https?://wandb\.ai/(?P<entity>[^/]+)/(?P<project>[^/]+)/runs/(?P<run_id>[A-Za-z0-9]+)"
)

_API_TIMEOUT_S = 10


@dataclass(frozen=True)
class Progress:
    step: int
    total: int
    runtime_s: float


def parse_wandb_url(url: str | None) -> tuple[str, str, str] | None:
    """Pull ``(entity, project, run_id)`` out of a WandB run URL.

    Returns ``None`` for empty input or any URL that doesn't match the
    canonical ``https://wandb.ai/<entity>/<project>/runs/<id>`` shape.
    Trailing path segments (``/overview``, ``/files``) are tolerated.
    """
    if not url:
        return None
    m = _WANDB_RUN_URL_RE.match(url)
    if m is None:
        return None
    return m.group("entity"), m.group("project"), m.group("run_id")


def fetch_progress(url: str | None, project_cfg: Mapping[str, Any] | None) -> Progress | None:
    """Pull current step + total + runtime from the WandB run at ``url``.

    ``project_cfg`` is the project's ``progress`` block (see
    :mod:`odysseus.config`); ``total_key`` is required, ``step_key`` and
    ``runtime_key`` default to WandB's auto-logged ``_step`` / ``_runtime``.

    Returns a :class:`Progress` on success, ``None`` if any of:

    * url is missing or malformed
    * project_cfg is missing or has no ``total_key``
    * the WandB SDK is not importable
    * the run can't be fetched (network, auth, deleted)
    * the configured keys aren't present in ``run.summary`` / ``run.config``
    * the resolved ``total`` is non-positive

    All errors are caught and logged at warning level; the caller can
    safely retry on the next tick without special-casing.
    """
    if not project_cfg:
        return None
    parts = parse_wandb_url(url)
    if parts is None:
        return None
    entity, project, run_id = parts

    total_key = project_cfg.get("total_key")
    if not total_key:
        return None
    step_key = project_cfg.get("step_key") or "_step"
    runtime_key = project_cfg.get("runtime_key") or "_runtime"

    try:
        import wandb
    except ImportError:
        logger.warning("wandb_sdk_missing")
        return None

    path = f"{entity}/{project}/{run_id}"
    try:
        api = wandb.Api(timeout=_API_TIMEOUT_S)
        run = api.run(path)
    except Exception as e:
        logger.warning("wandb_api_fetch_failed", extra={"path": path, "error": str(e)})
        return None

    try:
        summary = dict(run.summary)
    except Exception:
        summary = {}
    try:
        config = dict(run.config)
    except Exception:
        config = {}

    step_raw = _dot_get(summary, step_key)
    total_raw = _dot_get(config, total_key)
    runtime_raw = _dot_get(summary, runtime_key)
    if step_raw is None or total_raw is None:
        return None

    try:
        step = int(step_raw)
        total = int(total_raw)
        runtime_s = float(runtime_raw) if runtime_raw is not None else 0.0
    except (TypeError, ValueError):
        return None
    if total <= 0:
        return None
    return Progress(step=step, total=total, runtime_s=runtime_s)


def _dot_get(obj: Any, key: str) -> Any:
    """Look up ``key`` in ``obj``, descending dotted segments into nested dicts.

    ``key='train.total_steps'`` against ``{'train': {'total_steps': 1000}}``
    returns ``1000``. A literal-key fallback handles configs that store the
    dotted name as a single flat key (some Hydra setups do this). Returns
    ``None`` if the path can't be resolved.
    """
    if obj is None:
        return None
    if isinstance(obj, Mapping) and key in obj:
        return obj[key]
    cur: Any = obj
    for part in key.split("."):
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur
