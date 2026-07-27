# odysseus

Persistent priority-aware queue daemon + web UI for SSH-dispatching GPU worker jobs across the ATLAS-RL fleet.

> Named after Odysseus, king of Ithaca — the strategist who kept his crew coordinated across long voyages. Companion to `watchman` (who stands guard).

## What it does

- Long-running daemon on the Mac that keeps both GPU workers saturated by pulling tasks off a persistent filesystem queue whenever a slot opens up.
- Web dashboard (`http://mac.local:8787`) showing live worker load, running tasks, queued backlog, and recent history — enqueue, cancel, requeue, and bump priority from the browser.
- Watchman agents on port 8085 are used as the idle / health signal.

## Install

```
uv tool install --from git+ssh://git@github.com/ATLAS-RL/odysseus.git odysseus
# keep both services alive (admission + UI are now separate processes)
launchctl load ~/Library/LaunchAgents/com.ivantha.odysseus.plist        # odysseus daemon
launchctl load ~/Library/LaunchAgents/com.ivantha.odysseus-web.plist    # odysseus web (:8787)
```

## CLI

```
odysseus daemon                       # admission loop (no UI)
odysseus web                          # web UI on :8787 (no admission loop)
odysseus enqueue --project X --priority 5 [--name LABEL] [--description TEXT] -- CMD
odysseus enqueue-seeds --project X --condition aux_w05 --seeds 0-20 \
    [--name 'seed {seed}'] [--description 'sweep {condition}']
odysseus enqueue-seeds ... --dry-run  # preview generated commands without enqueuing
odysseus enqueue-reeval --campaign runs/<path> --top-k 5
odysseus status                       # table of queued/running/recent
odysseus inspect <task-id>            # pretty-print task state + log tail
odysseus pause | odysseus resume
odysseus cancel <task-id>
odysseus bump-project <project> --delta 5 [--campaign <id>]   # bulk priority bump
odysseus cancel-project <project> --yes [--campaign <id>]     # bulk cancel queued
```

## Layout

```
src/odysseus/
  cli.py          # argparse entrypoints (daemon / web / supervise / enqueue / …)
  ssh.py          # ssh argv builders for the detached (setsid nohup) family
  runner.py       # RemoteProc + tail-mirror drain thread (detached lifecycle)
  supervisor.py   # per-task lifecycle — one process per live task
  queue.py        # FS-backed queue FSM (queued/running/done/failed)
  models.py       # Task, WorkerStatus, YAML (de)serialize
  watchman.py     # async HTTP client for worker metrics
  priority.py     # task selection policy (user-tunable)
  daemon.py       # admission loop (main-thread run_forever)
  api.py          # FastAPI + HTMX web UI (uvicorn runs standalone via `odysseus web`)
  web/templates/  # Jinja2 templates
```

## Configuration

Queue root at `~/.odysseus/` (override via `ODYSSEUS_HOME`):

```
~/.odysseus/
  config.yaml         # workers, per-project defaults
  queue/
    queued/
    running/
    done/
    failed/
  logs/               # per-task stdout/stderr
```

`config.yaml` example:

```yaml
workers:
  - name: ivantha-worker-0
    ssh_host: ivantha-worker-0
    metrics_url: http://ivantha-worker-0.local:8085/metrics
    max_per_worker: 4
  - name: ivantha-worker-1
    ssh_host: ivantha-worker-1
    metrics_url: http://ivantha-worker-1.local:8085/metrics
    max_per_worker: 4

daemon:
  ui_host: 0.0.0.0
  ui_port: 8787
  poll_interval_s: 5

projects:
  exp-3-foveated-vision:
    default_exclude_workers: [ivantha-worker-0]
  exp-2-progressive-sensory-development:
    aux_conditions_device: cpu   # workaround for aux_w*+CUDA deadlock
```

### Hot-reload

Edits to `~/.odysseus/config.yaml` apply on `SIGHUP` without restarting the
daemon — in-flight subprocesses keep running. `poll_interval_s`,
`down_after_fails`, `ssh_probe_timeout_s`, `max_task_attempts`,
`reconcile_stale_hours`, the `projects` map, and additions to the workers
list are safe to hot-reload. Changes to `ui_host` / `ui_port` and removals
of workers that are currently holding a task require a restart and are
logged as skipped.

```
kill -HUP "$(launchctl list | awk '/com.ivantha.odysseus/ {print $1}')"
# or, for a foreground daemon:
kill -HUP <pid>
```

## Web UI

The dashboard (`http://mac.local:8787`) polls queued/running/recent every
few seconds. A filter bar above the tables narrows by project, worker,
campaign, state, and exit code — filters are substring matches and persist
across polls. Row checkboxes plus the bulk toolbar bump (+5), cancel, or
requeue the selection in one shot; selection survives the HTMX refresh.
