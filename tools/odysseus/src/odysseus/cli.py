"""odysseus CLI entrypoint."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import asdict

import uvicorn
import yaml

from . import campaign as campaign_mod
from . import config as cfg
from . import enqueue_service, logging_setup
from . import supervisor as supervisor_mod
from .api import create_app
from .daemon import Daemon
from .models import Task, TaskState
from .queue import Queue

logger = logging.getLogger("odysseus.cli")


def _queue() -> Queue:
    cfg.ensure_home()
    return Queue(cfg.queue_root())


def _join_command(tokens: list[str]) -> str:
    if tokens and tokens[0] == "--":
        tokens = tokens[1:]
    return " ".join(tokens)


def _cmd_daemon(_args: argparse.Namespace) -> int:
    """Admission loop only. The web UI lives in ``odysseus web`` now.

    Runs ``daemon.run_forever()`` on the main thread — no uvicorn, no
    background thread juggling. Signal handlers install cleanly because
    they're being installed from the main thread of the process that
    owns the loop. Writes a pidfile at ``~/.odysseus/daemon.pid`` so
    the web process can SIGHUP us after config changes.
    """
    logging_setup.configure()
    config = cfg.load_config()
    queue = _queue()
    daemon = Daemon(config, queue)

    pidfile = cfg.home_dir() / "daemon.pid"
    try:
        pidfile.write_text(f"{os.getpid()}\n")
    except OSError as e:
        logging.getLogger("odysseus.daemon").warning(
            "pidfile_write_failed", extra={"error": str(e), "path": str(pidfile)}
        )

    logging.getLogger("odysseus.daemon").info(
        "daemon_started", extra={"mode": "admission-only", "pid": os.getpid()}
    )
    try:
        daemon.run_forever()
    finally:
        try:
            pidfile.unlink(missing_ok=True)
        except OSError:
            pass
    return 0


def _cmd_web(_args: argparse.Namespace) -> int:
    """Run the web UI in its own process, without the admission loop.

    ``create_app(..., daemon=None)`` is the pre-existing seam — every GET
    route already has a ``daemon is None`` fallback that queries the queue
    from disk and polls Watchman on each refresh. POST routes that mutate
    config write the new values to disk and SIGHUP the admission daemon
    via its pidfile, so hot-reload still works across the process split.
    """
    logging_setup.configure()
    config = cfg.load_config()
    queue = _queue()
    app = create_app(queue, config, daemon=None)

    logging.getLogger("odysseus.api").info(
        "web_started",
        extra={"host": config.daemon.ui_host, "port": config.daemon.ui_port},
    )
    uvicorn.run(app, host=config.daemon.ui_host, port=config.daemon.ui_port, log_level="info")
    return 0


def _cmd_supervise(args: argparse.Namespace) -> int:
    """Hidden entry point used by :func:`supervisor.spawn_supervisor`.

    Not intended for humans — the admission daemon spawns this via
    ``start_new_session=True`` so the resulting process survives a daemon
    restart. Returns 0 on clean finalisation, 1 on abnormal exit (task
    YAML missing, unreadable, etc.).
    """
    logging_setup.configure()
    return supervisor_mod.supervise(args.task_id, adopt=args.adopt)


def _cmd_enqueue(args: argparse.Namespace) -> int:
    command = _join_command(args.command)
    if not command:
        print("Error: provide a command after --", file=sys.stderr)
        return 2
    queue = _queue()
    config = cfg.load_config()
    result = enqueue_service.enqueue_one(
        queue,
        config,
        project=args.project,
        command=command,
        priority=args.priority,
        condition=args.condition,
        device=args.device,
        name=args.name,
        description=args.description,
        exclude_workers=args.exclude_worker,
        prefer_worker=args.prefer_worker,
        requires=args.require,
        min_gpu_mb=args.min_gpu_mb,
        depends_on=args.depends_on,
        campaign=args.campaign,
        dedup=args.dedup,
        results_path=args.results_path,
        skip_validation=args.skip_validation,
        force=args.force,
    )
    if result.preflight_warning:
        print(result.preflight_warning, file=sys.stderr)
        if not result.ok and result.error == result.preflight_warning:
            print(
                "Hint: pass --force to enqueue anyway, or --skip-validation to bypass the probe.",
                file=sys.stderr,
            )
    if not result.ok:
        if result.duplicate_of:
            print(
                f"Skipped (duplicate of {result.duplicate_of}): {result.task_id}",
                file=sys.stderr,
            )
        return 2
    campaign_id = campaign_mod.derive_campaign_id(args.campaign)
    campaign_tag = f" campaign={campaign_id}" if campaign_id else ""
    print(f"Enqueued {result.task_id} (priority={args.priority}){campaign_tag}")
    return 0


def _cmd_enqueue_seeds(args: argparse.Namespace) -> int:
    queue = _queue()
    config = cfg.load_config()
    seeds = enqueue_service.parse_seed_range(args.seeds)
    result = enqueue_service.enqueue_seeds(
        queue,
        config,
        project=args.project,
        condition=args.condition,
        seeds=seeds,
        priority=args.priority,
        script=args.script,
        cmd_template=args.cmd_template,
        name_template=args.name,
        description_template=args.description,
        campaign=args.campaign,
        exclude_workers=args.exclude_worker,
        prefer_worker=args.prefer_worker,
        requires=args.require,
        min_gpu_mb=args.min_gpu_mb,
        dry_run=args.dry_run,
        dedup=args.dedup,
        skip_validation=args.skip_validation,
        force=args.force,
    )
    if result.preflight_warning:
        print(result.preflight_warning, file=sys.stderr)
    if result.aborted_reason:
        print(
            "Hint: pass --force to enqueue anyway, or --skip-validation to bypass the probe.",
            file=sys.stderr,
        )
        return 2
    if args.dry_run:
        for c in result.commands:
            if c.skipped:
                print(f"  skip  {c.task_id}  ({c.reason or 'skipped'})")
            else:
                dev = c.device or "-"
                print(f"  queue {c.task_id}  p={args.priority}  device={dev}  {c.command}")
    campaign_id = campaign_mod.derive_campaign_id(args.campaign)
    campaign_tag = f" under campaign={campaign_id}" if campaign_id else ""
    verb = "Would enqueue" if args.dry_run else "Enqueued"
    queued_count = (
        len(result.commands) - sum(1 for c in result.commands if c.skipped)
        if args.dry_run
        else len(result.queued_ids)
    )
    print(
        f"{verb} {queued_count} task(s); skipped {len(result.skipped_ids)} existing{campaign_tag}"
    )
    return 0


def _cmd_requeue_campaign(args: argparse.Namespace) -> int:
    queue = _queue()
    buckets = queue.list_by_campaign(args.campaign_id)
    if args.failed_only:
        states = (TaskState.FAILED,)
    else:
        states = (TaskState.FAILED, TaskState.DONE)
    targets = [t for s in states for t in buckets[s]]
    if not targets:
        print(f"No matching tasks in campaign {args.campaign_id}")
        return 0
    requeued = 0
    for t in targets:
        try:
            queue.requeue(t.id, next_retry_at=None, last_error=None)
            requeued += 1
        except FileNotFoundError:
            continue
    total = sum(len(buckets[s]) for s in states)
    print(f"Requeued {requeued} of {total} task(s) in campaign {args.campaign_id}")
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    queue = _queue()
    s = queue.stats()
    running = queue.list_running()
    queued = queue.list_queued()
    if getattr(args, "json", False):
        payload = {
            "stats": asdict(s),
            "running": [_task_dict(t, state="running") for t in running],
            "queued": [_task_dict(t, state="queued") for t in queued[:20]],
        }
        print(json.dumps(payload, indent=2, default=str))
        return 0
    print(f"queued={s.queued} running={s.running} done={s.done} failed={s.failed}")
    for t in running:
        print(f"  RUN  {t.id:40s} {t.worker}")
    for t in queued[:20]:
        print(f"  QUE  p={t.priority:>2}  {t.id:40s}  {t.project}")
    return 0


def _cmd_pause(_args: argparse.Namespace) -> int:
    (cfg.home_dir() / "PAUSED").touch()
    print("Paused admission. Running tasks keep going.")
    return 0


def _cmd_resume(_args: argparse.Namespace) -> int:
    (cfg.home_dir() / "PAUSED").unlink(missing_ok=True)
    print("Resumed.")
    return 0


def _cmd_drain(args: argparse.Namespace) -> int:
    """Stop new admissions, let in-flight tasks finish.

    Without ``--wait``, touches the DRAINING flag and returns immediately.
    With ``--wait``, polls the queue every 2 s and returns once both
    queued/ and running/ are empty (at which point the daemon has already
    cleared the flag and fired the drain_completed notification).
    """
    flag = cfg.home_dir() / "DRAINING"
    flag.touch()
    if not args.wait:
        print("Draining. New admissions stopped; in-flight tasks keep running.")
        return 0
    queue = _queue()
    print("Draining. Waiting for the queue to empty...")
    try:
        while True:
            s = queue.stats()
            if s.queued == 0 and s.running == 0:
                print("Queue empty. Drain complete.")
                return 0
            print(f"  queued={s.queued} running={s.running}", flush=True)
            time.sleep(2.0)
    except KeyboardInterrupt:
        print("Drain wait cancelled (flag remains set).", file=sys.stderr)
        return 130


def _cmd_undrain(_args: argparse.Namespace) -> int:
    (cfg.home_dir() / "DRAINING").unlink(missing_ok=True)
    print("Undrained. Admission will resume on the next tick.")
    return 0


def _cmd_pause_worker(args: argparse.Namespace) -> int:
    """Stop new admissions to a single worker; with --evict, also requeue
    every in-flight task on it."""
    workers_dir = cfg.home_dir() / "workers"
    workers_dir.mkdir(parents=True, exist_ok=True)
    (workers_dir / f"{args.worker}.PAUSED").touch()
    if args.evict:
        (workers_dir / f"{args.worker}.EVICT").touch()
        print(
            f"Paused {args.worker}. Evict requested — in-flight tasks will be "
            "SIGTERM'd and requeued on the daemon's next tick."
        )
    else:
        print(
            f"Paused {args.worker}. New admissions stopped; in-flight tasks "
            "keep running until they finish."
        )
    return 0


def _cmd_resume_worker(args: argparse.Namespace) -> int:
    """Re-enable admissions to a worker."""
    flag = cfg.home_dir() / "workers" / f"{args.worker}.PAUSED"
    flag.unlink(missing_ok=True)
    print(f"Resumed {args.worker}.")
    return 0


def _cmd_cancel(args: argparse.Namespace) -> int:
    _queue().cancel(args.task_id)
    print(f"Cancelled {args.task_id}")
    return 0


def _cmd_freeze(args: argparse.Namespace) -> int:
    """SIGSTOP a running task's remote process group via the supervisor.

    The supervisor's monitor loop polls for the flag every poll tick
    (≤ 5s default) and SSH-routes ``kill -STOP -<pgid>``. Slot accounting
    and GPU-memory occupancy are unchanged — this is a state-preservation
    primitive, not a resource-yielding one.
    """
    queue = _queue()
    where = queue.where(args.task_id)
    if where != TaskState.RUNNING:
        state_str = where.value if where is not None else "missing"
        print(
            f"freeze: {args.task_id} is not running (state: {state_str})",
            file=sys.stderr,
        )
        return 1
    supervisor_mod.request_freeze(cfg.home_dir(), args.task_id)
    print(
        f"Freeze requested for {args.task_id}; supervisor will SIGSTOP its "
        f"remote process group on the next tick (≤ 5s)."
    )
    return 0


def _cmd_thaw(args: argparse.Namespace) -> int:
    """SIGCONT a frozen task's remote process group via the supervisor."""
    queue = _queue()
    where = queue.where(args.task_id)
    if where != TaskState.RUNNING:
        state_str = where.value if where is not None else "missing"
        print(
            f"thaw: {args.task_id} is not running (state: {state_str})",
            file=sys.stderr,
        )
        return 1
    supervisor_mod.request_thaw(cfg.home_dir(), args.task_id)
    print(f"Thaw requested for {args.task_id}; supervisor will SIGCONT on the next tick (≤ 5s).")
    return 0


def _cmd_freeze_campaign(args: argparse.Namespace) -> int:
    """Freeze every running task in a campaign by writing one flag per task."""
    queue = _queue()
    home = cfg.home_dir()
    tasks = queue.list_running(campaign=args.campaign_id)
    if not tasks:
        print(f"freeze-campaign: no running tasks in campaign {args.campaign_id}")
        return 0
    for t in tasks:
        supervisor_mod.request_freeze(home, t.id)
    print(
        f"Freeze requested for {len(tasks)} task(s) in campaign {args.campaign_id}; "
        f"supervisors will SIGSTOP on their next ticks (≤ 5s each)."
    )
    return 0


def _cmd_thaw_campaign(args: argparse.Namespace) -> int:
    """Thaw every frozen task in a campaign."""
    queue = _queue()
    home = cfg.home_dir()
    tasks = queue.list_running(campaign=args.campaign_id)
    if not tasks:
        print(f"thaw-campaign: no running tasks in campaign {args.campaign_id}")
        return 0
    for t in tasks:
        supervisor_mod.request_thaw(home, t.id)
    print(f"Thaw requested for {len(tasks)} task(s) in campaign {args.campaign_id}.")
    return 0


def _cmd_log(args: argparse.Namespace) -> int:
    queue = _queue()
    log_path = queue.log_path(args.task_id)
    if queue.where(args.task_id) is None and not log_path.exists():
        print(f"Not found: {args.task_id}", file=sys.stderr)
        return 1
    if not log_path.exists():
        print("(no log yet)", file=sys.stderr)
        return 0 if args.follow else 1

    try:
        with log_path.open("r", encoding="utf-8", errors="replace") as f:
            if args.lines is not None:
                tail = f.readlines()[-args.lines :]
                sys.stdout.writelines(tail)
            else:
                sys.stdout.write(f.read())
            sys.stdout.flush()
            if not args.follow:
                return 0

            # -f mode: keep reading; terminate once task reaches done/failed
            # and two empty polls confirm the file is fully flushed.
            idle_after_finish = 0
            while True:
                line = f.readline()
                if line:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    idle_after_finish = 0
                    continue
                state = queue.where(args.task_id)
                if state is not None and state.value in ("done", "failed"):
                    idle_after_finish += 1
                    if idle_after_finish >= 2:
                        return 0
                time.sleep(0.2)
    except KeyboardInterrupt:
        return 130


def _cmd_logs_campaign(args: argparse.Namespace) -> int:
    """Multiplex log files of all tasks in a campaign, prefixed by task_id.

    Tails every task in the campaign currently in queued/ or running/, plus
    any newly-admitted task discovered during polling. Exits once no tasks
    remain in queued/ or running/ and each watched file has been idle for
    two consecutive polls (matches the single-task ``log -f`` idiom).
    """
    queue = _queue()
    campaign_id = args.campaign

    # task_id -> (file_handle, last_pos, idle_polls)
    open_files: dict[str, list] = {}
    idle_polls = 0

    def _active_task_ids() -> set[str]:
        buckets = queue.list_by_campaign(campaign_id)
        return {t.id for state in (TaskState.QUEUED, TaskState.RUNNING) for t in buckets[state]}

    def _open_task(task_id: str) -> None:
        path = queue.log_path(task_id)
        try:
            f = path.open("r", encoding="utf-8", errors="replace")
        except FileNotFoundError:
            return
        if args.from_end:
            f.seek(0, 2)
        open_files[task_id] = [f, f.tell(), 0]
        print(f"[{task_id}] --- following ---", flush=True)

    # Seed: any tasks already queued/running at startup.
    initial = _active_task_ids()
    if not initial:
        print(
            f"No queued/running tasks in campaign {campaign_id}",
            file=sys.stderr,
        )
        return 1
    for tid in sorted(initial):
        _open_task(tid)

    try:
        while True:
            any_output = False
            for tid, state in list(open_files.items()):
                f = state[0]
                while True:
                    line = f.readline()
                    if not line:
                        break
                    sys.stdout.write(f"[{tid}] {line}")
                    any_output = True
                state[1] = f.tell()
                sys.stdout.flush()

            # Rescan for newly-admitted tasks in this campaign.
            for tid in _active_task_ids():
                if tid not in open_files:
                    _open_task(tid)

            remaining = _active_task_ids()
            if not remaining:
                idle_polls += 1
                # Let file-buffer flushes catch up before declaring done.
                if idle_polls >= 2 and not any_output:
                    break
            else:
                idle_polls = 0

            if not any_output:
                time.sleep(0.5)
    except KeyboardInterrupt:
        return 130
    finally:
        for tid, state in open_files.items():
            try:
                state[0].close()
            except Exception:
                pass
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    queue = _queue()
    state = queue.where(args.task_id)
    if state is None:
        print(f"Not found: {args.task_id}", file=sys.stderr)
        return 1
    path = queue.root / state.value / f"{args.task_id}.yaml"
    task = Task.from_yaml_path(path)
    log_path = queue.log_path(task.id)
    log_tail_lines: list[str] = []
    if log_path.exists():
        log_tail_lines = log_path.read_text(errors="replace").splitlines()[-20:]

    if getattr(args, "json", False):
        data = _task_dict(task, state=state.value)
        data["log_path"] = str(log_path)
        data["log_tail"] = "\n".join(log_tail_lines)
        print(json.dumps(data, indent=2, default=str))
        return 0

    data = {
        "id": task.id,
        "state": state.value,
        "name": task.name,
        "description": task.description,
        "project": task.project,
        "campaign_id": task.campaign_id,
        "priority": task.priority,
        "worker": task.worker,
        "attempts": task.attempts,
        "exit_code": task.exit_code,
        "created_at": task.created_at,
        "claimed_at": task.claimed_at,
        "finished_at": task.finished_at,
        "next_retry_at": task.next_retry_at,
        "failure_reason": task.failure_reason,
        "last_error": task.last_error,
        "wandb_run_url": task.wandb_run_url,
        "constraints": {
            "device": task.constraints.device,
            "exclude_workers": list(task.constraints.exclude_workers),
        },
        "command": task.command,
    }
    print(yaml.safe_dump(data, sort_keys=False).rstrip())
    print(f"\nlog: {log_path}")
    if log_tail_lines:
        print("--- last 20 lines ---")
        for line in log_tail_lines:
            print(line)
    elif not log_path.exists():
        print("(no log yet)")
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    queue = _queue()
    state = args.state
    filters = {
        "project": args.project,
        "worker": args.worker,
        "campaign": args.campaign,
    }
    rows: list[tuple[str, Task]] = []
    if state in ("queued", "all"):
        for t in queue.list_queued(**filters):
            rows.append(("queued", t))
    if state in ("running", "all"):
        for t in queue.list_running(**filters):
            rows.append(("running", t))
    if state in ("done", "failed", "all"):
        recent_state = None if state == "all" else state
        for t in queue.list_recent(args.limit, state=recent_state, **filters):
            # list_recent already filters done/failed by mtime; preserve its order.
            rows.append((t.exit_code == 0 and "done" or "failed", t))

    if args.frozen:
        rows = [(s, t) for s, t in rows if t.frozen]
    elif args.no_frozen:
        rows = [(s, t) for s, t in rows if not t.frozen]

    rows = rows[: args.limit]

    if args.json:
        print(
            json.dumps(
                [_task_dict(t, state=s) for s, t in rows],
                indent=2,
                default=str,
            )
        )
        return 0

    if not rows:
        print("(no matching tasks)")
        return 0
    for s, t in rows:
        bits = [
            s.upper().ljust(7),
            f"p={t.priority:>2}",
            t.id,
            t.project,
        ]
        if t.worker:
            bits.append(f"@{t.worker}")
        if t.frozen:
            bits.append("FROZEN")
        if t.exit_code is not None:
            bits.append(f"exit={t.exit_code}")
        print("  ".join(bits))
    return 0


def _task_dict(task: Task, *, state: str | None = None) -> dict:
    """Serialize a Task to a JSON-friendly dict, with optional state tag."""
    data = asdict(task)
    if state is not None:
        # Place state up top for readability in indented JSON.
        data = {"state": state, **data}
    return data


def _cmd_bump_project(args: argparse.Namespace) -> int:
    queue = _queue()
    tasks = queue.list_by_project(args.project, states=("queued",), campaign=args.campaign)
    if not tasks:
        print(f"No queued tasks for project {args.project}")
        return 0
    bumped = 0
    for t in tasks:
        try:
            queue.bump(t.id, delta=args.delta)
            bumped += 1
        except FileNotFoundError:
            continue
    suffix = f" (campaign={args.campaign})" if args.campaign else ""
    print(f"Bumped {bumped} task(s) in project {args.project}{suffix} by +{args.delta}")
    return 0


def _cmd_archive(args: argparse.Namespace) -> int:
    queue = _queue()
    counts = queue.archive_older_than(args.older_than_days, dry_run=args.dry_run)
    verb = "Would archive" if args.dry_run else "Archived"
    print(
        f"{verb} done={counts['done']} failed={counts['failed']} "
        f"logs={counts['logs']} skipped={counts['skipped']}"
    )
    return 0


def _cmd_cancel_project(args: argparse.Namespace) -> int:
    queue = _queue()
    tasks = queue.list_by_project(args.project, states=("queued",), campaign=args.campaign)
    if not tasks:
        print(f"No queued tasks for project {args.project}")
        return 0
    if not args.yes:
        print(f"Would cancel {len(tasks)} queued task(s) in project {args.project}:")
        for t in tasks[:20]:
            print(f"  {t.id}  p={t.priority}")
        if len(tasks) > 20:
            print(f"  ... {len(tasks) - 20} more")
        print("Re-run with --yes to confirm.")
        return 0
    cancelled = 0
    for t in tasks:
        try:
            queue.cancel(t.id)
            cancelled += 1
        except FileNotFoundError:
            continue
    suffix = f" (campaign={args.campaign})" if args.campaign else ""
    print(f"Cancelled {cancelled} task(s) in project {args.project}{suffix}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="odysseus")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser(
        "daemon", help="admission loop (no UI — run `odysseus web` separately)"
    ).set_defaults(func=_cmd_daemon)
    sub.add_parser(
        "web", help="web UI (no admission loop — run `odysseus daemon` separately)"
    ).set_defaults(func=_cmd_web)

    # Hidden: spawned by the admission daemon, never by humans.
    sp = sub.add_parser("supervise", help=argparse.SUPPRESS)
    sp.add_argument("task_id")
    sp.add_argument("--adopt", action="store_true", help=argparse.SUPPRESS)
    sp.set_defaults(func=_cmd_supervise)

    sp = sub.add_parser("enqueue")
    sp.add_argument("--project", required=True)
    sp.add_argument("--priority", type=int, default=5)
    sp.add_argument("--condition", default=None)
    sp.add_argument("--device", default=None)
    sp.add_argument("--name", default=None, help="short human-readable label (optional)")
    sp.add_argument(
        "--description",
        default=None,
        help="free-text explanation, shown on the task detail page (optional)",
    )
    sp.add_argument("--exclude-worker", action="append", default=[])
    sp.add_argument(
        "--prefer-worker",
        default=None,
        help="soft affinity: place on this worker first; spill to others only "
        "if it is full. Never gates eligibility — use --exclude-worker for "
        "hard exclusion.",
    )
    sp.add_argument(
        "--require",
        action="append",
        default=[],
        help=(
            "require worker tag (repeatable); task runs only on workers "
            "carrying all required tags"
        ),
    )
    sp.add_argument(
        "--min-gpu-mb",
        type=int,
        default=None,
        help="minimum free VRAM (MB) the worker must have to admit this task",
    )
    sp.add_argument(
        "--depends-on",
        action="append",
        default=[],
        help="parent task id that must be in done/ first (repeatable)",
    )
    sp.add_argument("--campaign", default=None, help="override CWD-derived campaign id")
    sp.add_argument(
        "--dedup",
        action="store_true",
        help="reject this task if an active duplicate exists (matching "
        "project + command + constraints)",
    )
    sp.add_argument(
        "--results-path",
        default=None,
        help="absolute path to this task's results.json; overrides the "
        "campaign-comparison page's convention-based path resolution",
    )
    sp.add_argument(
        "--skip-validation",
        action="store_true",
        help="skip the worker pre-flight check (cwd / script / venv / syntax)",
    )
    sp.add_argument(
        "--force",
        action="store_true",
        help="enqueue even if pre-flight validation reports failures",
    )
    sp.add_argument("command", nargs=argparse.REMAINDER)
    sp.set_defaults(func=_cmd_enqueue)

    sp = sub.add_parser("enqueue-seeds")
    sp.add_argument("--project", required=True)
    sp.add_argument("--condition", required=True)
    sp.add_argument("--seeds", required=True, help="e.g. '0-20' or '0,1,2,10-15'")
    sp.add_argument("--priority", type=int, default=5)
    sp.add_argument("--script", default=None, help="phase script stem")
    sp.add_argument("--cmd-template", default=None, help="override command; {seed}, {condition}")
    sp.add_argument(
        "--name",
        default=None,
        help="short label per task; supports {seed} and {condition} placeholders",
    )
    sp.add_argument(
        "--description",
        default=None,
        help="free-text per task; supports {seed} and {condition} placeholders",
    )
    sp.add_argument("--campaign", default=None, help="override CWD-derived campaign id")
    sp.add_argument("--exclude-worker", action="append", default=[])
    sp.add_argument(
        "--prefer-worker",
        default=None,
        help="soft affinity: place on this worker first; spill to others only " "if it is full",
    )
    sp.add_argument(
        "--require",
        action="append",
        default=[],
        help="require worker tag (repeatable)",
    )
    sp.add_argument(
        "--min-gpu-mb",
        type=int,
        default=None,
        help="minimum free VRAM (MB) the worker must have for each enqueued task",
    )
    sp.add_argument(
        "--dry-run",
        action="store_true",
        help="print generated commands without enqueuing",
    )
    sp.add_argument(
        "--dedup",
        action="store_true",
        help="skip any seed whose fingerprint matches an active task",
    )
    sp.add_argument(
        "--skip-validation",
        action="store_true",
        help="skip the worker pre-flight check (cwd / script / venv / syntax)",
    )
    sp.add_argument(
        "--force",
        action="store_true",
        help="enqueue even if pre-flight validation reports failures",
    )
    sp.set_defaults(func=_cmd_enqueue_seeds)

    sp = sub.add_parser(
        "requeue-campaign",
        help="requeue failed (and optionally done) tasks in a campaign",
    )
    sp.add_argument("campaign_id")
    sp.add_argument(
        "--failed-only",
        action="store_true",
        default=True,
        help="only requeue tasks in failed/ (default)",
    )
    sp.add_argument(
        "--include-done",
        action="store_false",
        dest="failed_only",
        help="also requeue tasks already in done/",
    )
    sp.set_defaults(func=_cmd_requeue_campaign)

    sp = sub.add_parser("status")
    sp.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    sp.set_defaults(func=_cmd_status)
    sub.add_parser("pause").set_defaults(func=_cmd_pause)
    sub.add_parser("resume").set_defaults(func=_cmd_resume)

    sp = sub.add_parser("drain", help="stop new admissions; let in-flight finish")
    sp.add_argument(
        "--wait",
        action="store_true",
        help="block until queued and running are both empty",
    )
    sp.set_defaults(func=_cmd_drain)
    sub.add_parser("undrain", help="clear the drain flag manually").set_defaults(func=_cmd_undrain)

    sp = sub.add_parser("pause-worker", help="stop new admissions to a single worker")
    sp.add_argument("worker", help="worker name (e.g. ivantha-worker-0)")
    sp.add_argument(
        "--evict",
        action="store_true",
        help="also requeue all in-flight tasks on this worker (kill-and-requeue)",
    )
    sp.set_defaults(func=_cmd_pause_worker)
    sp = sub.add_parser("resume-worker", help="re-enable admissions to a worker")
    sp.add_argument("worker")
    sp.set_defaults(func=_cmd_resume_worker)

    sp = sub.add_parser("cancel")
    sp.add_argument("task_id")
    sp.set_defaults(func=_cmd_cancel)

    sp = sub.add_parser(
        "freeze",
        help="suspend a running task (SIGSTOP) without losing its runtime state",
    )
    sp.add_argument("task_id")
    sp.set_defaults(func=_cmd_freeze)

    sp = sub.add_parser(
        "thaw",
        help="resume a frozen task (SIGCONT)",
    )
    sp.add_argument("task_id")
    sp.set_defaults(func=_cmd_thaw)

    sp = sub.add_parser(
        "freeze-campaign",
        help="freeze every running task in a campaign",
    )
    sp.add_argument("campaign_id")
    sp.set_defaults(func=_cmd_freeze_campaign)

    sp = sub.add_parser(
        "thaw-campaign",
        help="thaw every running task in a campaign",
    )
    sp.add_argument("campaign_id")
    sp.set_defaults(func=_cmd_thaw_campaign)

    sp = sub.add_parser("inspect", help="pretty-print task state and log tail")
    sp.add_argument("task_id")
    sp.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    sp.set_defaults(func=_cmd_inspect)

    sp = sub.add_parser("list", help="list tasks with filters; supports --json")
    sp.add_argument(
        "--state",
        choices=("queued", "running", "done", "failed", "all"),
        default="all",
        help="filter by state (default: all)",
    )
    sp.add_argument("--project", default=None)
    sp.add_argument("--worker", default=None)
    sp.add_argument("--campaign", default=None)
    sp.add_argument("--limit", type=int, default=50, help="max rows (default: 50)")
    sp.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    frozen_group = sp.add_mutually_exclusive_group()
    frozen_group.add_argument(
        "--frozen",
        action="store_true",
        help="show only frozen tasks (those currently SIGSTOP'd by `freeze`)",
    )
    frozen_group.add_argument(
        "--no-frozen",
        action="store_true",
        help="hide frozen tasks",
    )
    sp.set_defaults(func=_cmd_list)

    sp = sub.add_parser("log", help="print (and optionally follow) a task's log file")
    sp.add_argument("task_id")
    sp.add_argument("-f", "--follow", action="store_true", help="follow live output (tail -f)")
    sp.add_argument(
        "-n",
        "--lines",
        type=int,
        default=None,
        help="show only the last N lines (before following, if -f)",
    )
    sp.set_defaults(func=_cmd_log)

    sp = sub.add_parser(
        "logs",
        help="multiplexed follow across every log in a campaign, prefixed by task_id",
    )
    sp.add_argument("--campaign", required=True, help="campaign id to follow")
    sp.add_argument(
        "--from-end",
        action="store_true",
        help="skip existing contents and only show new lines",
    )
    sp.set_defaults(func=_cmd_logs_campaign)

    sp = sub.add_parser("bump-project", help="bump priority of all queued tasks in a project")
    sp.add_argument("project")
    sp.add_argument("--delta", type=int, default=5, help="priority delta (default +5)")
    sp.add_argument("--campaign", default=None, help="restrict to one campaign")
    sp.set_defaults(func=_cmd_bump_project)

    sp = sub.add_parser("cancel-project", help="cancel all queued tasks in a project")
    sp.add_argument("project")
    sp.add_argument("--campaign", default=None, help="restrict to one campaign")
    sp.add_argument("--yes", action="store_true", help="confirm; without this, dry-run only")
    sp.set_defaults(func=_cmd_cancel_project)

    sp = sub.add_parser(
        "archive",
        help="move done/failed YAMLs and logs older than N days into archive/YYYY-MM/",
    )
    sp.add_argument("--older-than-days", type=int, required=True)
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=_cmd_archive)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
