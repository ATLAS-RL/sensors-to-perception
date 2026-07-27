"""Shared enqueue service used by both the CLI and the web UI.

CLI (``cli._cmd_enqueue``, ``cli._cmd_enqueue_seeds``) and web
(``api.act_enqueue``, ``api.act_enqueue_seeds``) both delegate here so the
project-constraint resolution, pre-flight check, dedup behaviour, and
seed-template expansion stay in one place.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from . import campaign as campaign_mod
from . import config as cfg
from . import preflight
from .models import Constraints, Task
from .queue import DuplicateTaskError, Queue


@dataclass
class EnqueueResult:
    """Outcome of a single :func:`enqueue_one` call.

    ``ok`` is ``True`` when the task is now in ``queued/``. ``ok`` is
    ``False`` for any rejection (pre-flight failure without ``force``, or
    a dedup hit). ``preflight_warning`` carries a soft note even on
    success — e.g. when ``--force`` overrode a real validation failure,
    the caller may want to surface that.
    """

    ok: bool
    task_id: str | None = None
    error: str | None = None
    duplicate_of: str | None = None
    preflight_warning: str | None = None


@dataclass
class SweepCommand:
    """One row in a sweep's preview / outcome table.

    ``skipped`` is ``True`` when the task already existed (idempotent
    re-run) or when a dedup hit was raised; ``reason`` is the short
    explanation displayed in the dry-run preview.
    """

    task_id: str
    command: str
    device: str | None = None
    skipped: bool = False
    reason: str | None = None


@dataclass
class SweepResult:
    """Outcome of an :func:`enqueue_seeds` call (real or dry-run).

    ``commands`` is always populated and is the canonical representation
    of the sweep — both the CLI's per-seed stderr lines and the web's
    dry-run preview table render directly from it. ``aborted_reason`` is
    set when pre-flight failed for the sample command and ``--force`` was
    not passed; in that case ``commands`` and ``queued_ids`` will be
    empty.
    """

    queued_ids: list[str] = field(default_factory=list)
    skipped_ids: list[str] = field(default_factory=list)
    commands: list[SweepCommand] = field(default_factory=list)
    preflight_warning: str | None = None
    aborted_reason: str | None = None


def parse_seed_range(spec: str) -> list[int]:
    """Parse ``"0-20"``, ``"0,1,2,10-15"``, or a mix into a list of ints."""
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def project_constraints(config: cfg.Config, project: str, condition: str | None) -> Constraints:
    """Apply per-project default constraints (``default_exclude_workers``,
    ``aux_conditions_device`` → ``device=cpu`` for ``aux_w*``)."""
    c = Constraints()
    p = config.project(project)
    c.exclude_workers = list(p.get("default_exclude_workers", []))
    if condition and p.get("aux_conditions_device") and condition.startswith("aux_w"):
        c.device = p["aux_conditions_device"]
    return c


def run_preflight(
    config: cfg.Config,
    constraints: Constraints,
    project: str,
    command: str,
    *,
    skip_validation: bool = False,
    force: bool = False,
) -> tuple[bool, str | None]:
    """Run the worker pre-flight check.

    Returns ``(proceed, warning)``:

    - ``(True, None)`` — passed cleanly, or skipped via ``skip_validation``
    - ``(True, "Pre-flight skipped: ...")`` — no reachable worker (best-effort)
    - ``(True, "Pre-flight failed on X: ... (enqueuing anyway)")`` — ``force=True``
    - ``(False, "Pre-flight failed on X: ...")`` — hard fail without ``force``
    """
    if skip_validation:
        return True, None
    candidates = preflight.candidate_workers(config.workers, exclude=constraints.exclude_workers)
    result = preflight.validate(project, command, candidates)
    if result.no_reachable_worker:
        msg = result.errors[0] if result.errors else "no reachable worker"
        return True, f"Pre-flight skipped: {msg}"
    if result.passed:
        return True, None
    err_lines = "; ".join(result.errors)
    failure = f"Pre-flight failed on {result.worker_used}: {err_lines}"
    if force:
        return True, f"{failure} (enqueuing anyway via --force)"
    return False, failure


def _build_seed_command(
    *, script: str | None, cmd_template: str | None, seed: int, condition: str
) -> str:
    """Default phase-script command, or substitute into ``cmd_template`` if set."""
    if cmd_template:
        return cmd_template.format(seed=seed, condition=condition)
    return (
        f".venv/bin/python scripts/run_{script or 'phase0'}.py "
        f"seed={seed} condition={condition}"
    )


def enqueue_one(
    queue: Queue,
    config: cfg.Config,
    *,
    project: str,
    command: str,
    priority: int = 5,
    condition: str | None = None,
    device: str | None = None,
    name: str | None = None,
    description: str | None = None,
    exclude_workers: Sequence[str] = (),
    prefer_worker: str | None = None,
    requires: Sequence[str] = (),
    min_gpu_mb: int | None = None,
    depends_on: Sequence[str] = (),
    campaign: str | None = None,
    dedup: bool = False,
    results_path: str | None = None,
    skip_validation: bool = False,
    force: bool = False,
) -> EnqueueResult:
    """Validate + enqueue a single task. Returns a structured result so the
    caller (CLI or web) can format its own user-facing output.

    Mirrors the body of ``cli._cmd_enqueue`` 1:1; the CLI now delegates here.
    """
    constraints = project_constraints(config, project, condition)
    if device:
        constraints.device = device
    if exclude_workers:
        constraints.exclude_workers = list(exclude_workers)
    if prefer_worker:
        constraints.prefer_worker = prefer_worker
    if requires:
        constraints.requires = list(requires)
    if min_gpu_mb:
        constraints.min_gpu_mem_mb = min_gpu_mb

    campaign_id = campaign_mod.derive_campaign_id(campaign)
    t = Task.new(
        project=project,
        command=command,
        priority=priority,
        constraints=constraints,
        campaign_id=campaign_id,
        name=name,
        description=description,
    )
    if depends_on:
        t.depends_on = list(depends_on)
    if results_path:
        t.results_path = results_path

    proceed, warning = run_preflight(
        config,
        constraints,
        project,
        command,
        skip_validation=skip_validation,
        force=force,
    )
    if not proceed:
        return EnqueueResult(ok=False, error=warning, preflight_warning=warning)

    try:
        queue.enqueue(t, dedup=dedup)
    except DuplicateTaskError as e:
        return EnqueueResult(
            ok=False,
            task_id=t.id,
            error=f"duplicate of {e.existing_id}",
            duplicate_of=e.existing_id,
        )
    return EnqueueResult(ok=True, task_id=t.id, preflight_warning=warning)


def enqueue_seeds(
    queue: Queue,
    config: cfg.Config,
    *,
    project: str,
    condition: str,
    seeds: Sequence[int],
    priority: int = 5,
    script: str | None = None,
    cmd_template: str | None = None,
    name_template: str | None = None,
    description_template: str | None = None,
    campaign: str | None = None,
    exclude_workers: Sequence[str] = (),
    prefer_worker: str | None = None,
    requires: Sequence[str] = (),
    min_gpu_mb: int | None = None,
    dry_run: bool = False,
    dedup: bool = False,
    skip_validation: bool = False,
    force: bool = False,
) -> SweepResult:
    """Enqueue (or preview) one task per seed in a sweep.

    Pre-flight runs once for the whole batch (every seed shares the same
    script template). Mirrors the body of ``cli._cmd_enqueue_seeds`` 1:1;
    the CLI now delegates here.
    """
    result = SweepResult()
    campaign_id = campaign_mod.derive_campaign_id(campaign)

    if not dry_run and seeds:
        sample_seed = seeds[0]
        sample_cmd = _build_seed_command(
            script=script,
            cmd_template=cmd_template,
            seed=sample_seed,
            condition=condition,
        )
        sample_constraints = project_constraints(config, project, condition)
        proceed, warning = run_preflight(
            config,
            sample_constraints,
            project,
            sample_cmd,
            skip_validation=skip_validation,
            force=force,
        )
        result.preflight_warning = warning
        if not proceed:
            result.aborted_reason = warning
            return result

    for s in seeds:
        task_id = f"{project}_{condition}_seed_{s:04d}"
        if queue.where(task_id) is not None:
            result.skipped_ids.append(task_id)
            result.commands.append(
                SweepCommand(
                    task_id=task_id,
                    command="",
                    skipped=True,
                    reason="already present",
                )
            )
            continue

        constraints = project_constraints(config, project, condition)
        if exclude_workers:
            constraints.exclude_workers = list(exclude_workers)
        if prefer_worker:
            constraints.prefer_worker = prefer_worker
        if requires:
            constraints.requires = list(requires)
        if min_gpu_mb:
            constraints.min_gpu_mem_mb = min_gpu_mb

        cmd = _build_seed_command(
            script=script, cmd_template=cmd_template, seed=s, condition=condition
        )
        name = (
            name_template.format(seed=s, condition=condition) if name_template is not None else None
        )
        description = (
            description_template.format(seed=s, condition=condition)
            if description_template is not None
            else None
        )

        result.commands.append(
            SweepCommand(
                task_id=task_id,
                command=cmd,
                device=constraints.device,
                skipped=False,
            )
        )

        if dry_run:
            continue

        t = Task(
            id=task_id,
            project=project,
            command=cmd,
            priority=priority,
            constraints=constraints,
            campaign_id=campaign_id,
            name=name,
            description=description,
        )
        try:
            queue.enqueue(t, dedup=dedup)
        except DuplicateTaskError:
            result.skipped_ids.append(task_id)
            result.commands[-1].skipped = True
            result.commands[-1].reason = "duplicate"
            continue
        result.queued_ids.append(task_id)

    return result
