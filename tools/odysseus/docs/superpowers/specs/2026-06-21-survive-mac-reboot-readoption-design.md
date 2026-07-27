# Survive a Mac reboot by re-adopting orphaned remote tasks

- **Date:** 2026-06-21
- **Status:** Approved design, pre-implementation
- **Scope:** `odysseus/` only (recovery path: `daemon.py`, `supervisor.py`, `runner.py`, `ssh.py`)
- **Goal:** A Mac reboot (or any Mac-side supervisor death) must not interrupt a training run whose remote process is still alive on the worker.

## 1. Problem

A training task has two halves on two machines:

- The **remote work** runs on a worker (`ivantha-worker-0/1`) under `setsid nohup` (`ssh.py:57` `build_launch_command`), writing `/tmp/odysseus/<task_id>.{log,pid,exit}`. Because it is detached from the SSH session, it survives SSH disconnect and a *Mac* reboot.
- The **supervisor** (`odysseus supervise <task_id>`) runs on the Mac, one process per live task. It owns log mirroring, progress polling, and finalisation.

When the Mac reboots, every Mac-side process dies (daemon, web, all supervisors), but the remote work keeps running on the worker. The interruption is not caused by the reboot itself. It is caused by odysseus's own recovery: on daemon restart, `_refresh_running` (`daemon.py:233`) sees each task's supervisor pidfile is dead and routes it to `_handle_stale_supervisor` (`daemon.py:297`), which **unconditionally** SSH-terminates the remote (`build_terminate_command`, `ssh.py:178`) and requeues the task. The governing principle today is "a silent orphaned remote is worse than a spurious rerun" (`daemon.py:300-305`).

Consequences per reboot, even with checkpoint-resume:

- Progress since the last checkpoint is discarded (for the current exp-8 DreamerV3 runs, up to ~10 min at `--run.save_every 600`).
- One retry attempt is consumed (`max_task_attempts: 3`).
- The worker pays a fresh XLA compile and replay-buffer reload on the rerun.

## 2. Goal and non-goals

**Goal.** Flip the recovery principle: when a supervisor is found dead but its remote is still alive, **re-adopt** the remote (spawn a fresh supervisor that re-attaches to the existing remote PID) instead of killing it. Net effect: zero training loss, no requeue, no attempt burned on a Mac reboot.

**Non-goals (explicitly out of scope).**

- **Closing the login gap.** The daemon is a LaunchAgent (`launchd/com.ivantha.odysseus.plist`, `RunAtLoad`+`KeepAlive`) and only restarts after a GUI login. Re-adoption therefore fires when the user logs in, not at boot. Training keeps running on the workers the whole time regardless; only the dashboard, log mirror, queue admission, and completion emails are dark until login. Converting to a system LaunchDaemon pulls in run-as-user and login-Keychain secret-access complications and is deferred. Decided 2026-06-21.
- **Moving the daemon off the Mac.** The Mac stays the orchestration hub.
- **Cross-worker-reboot survival.** A *worker* reboot legitimately sweeps `/tmp/odysseus/` and kills the remote; that case still requeues. This spec only addresses the *Mac*-side death.

## 3. What already exists (and makes this small)

The codebase is already factored for re-adoption:

- **`build_probe_command(worker, task_id)`** (`ssh.py:100`) is a one-shot status probe whose stdout is exactly one of `RUNNING`, `EXIT=<n>`, or `LOST`. The three-way answer we need is already a single SSH round-trip. Its parse lives in `runner._probe_via_ssh` returning `ProbeResult(kind="running"|"exited"|"lost", exit_code)` (`runner.py:235-258`).
- **`_attach_tail(worker, task_id, remote_pid, on_wandb_url)`** (`runner.py:186`) is already separate from `launch_remote` (`runner.py:133`). It builds a `RemoteProc` from an *existing* remote PID and respawns the `tail -F` mirror. "Re-attach without relaunching" is already a function.
- **`SupervisorState`** (`supervisor.py:85`: `task_id`, `worker`, `remote_pid`, `started_at`, `supervisor_pid`, `frozen`, `frozen_at`) is persisted to `~/.odysseus/supervisors/<id>.state` on the Mac disk and survives the reboot. The daemon therefore knows which remote PID to re-adopt.
- **`spawn_supervisor(task_id, *, wait_for_pidfile_s=5.0)`** (`supervisor.py:262`) already blocks until the child writes its pidfile, which is the existing guard against the daemon double-spawning during the spawn-to-pidfile window.
- **`_monitor`** (`supervisor.py:439`) already drives off `RemoteProc.check_exit` and already handles the case where the first probe returns `exited`.

## 4. Design

### 4.1 Daemon recovery: probe, then decide

Today `_refresh_running` collects stale states and calls `_handle_stale_supervisor` on each (`daemon.py:294-295`). `_handle_stale_supervisor` is rewritten from "always terminate + requeue" to "probe `state.worker`/`state.task_id` once, then branch." The probe is run the same way the terminate is run today: a direct `subprocess.run(build_probe_command(...), timeout=...)` inside the daemon, reusing the `ProbeResult` parse from `runner` (extract the parse helper so the grammar of `RUNNING`/`EXIT=<n>`/`LOST` has one owner; the daemon must not re-implement it).

| Probe result | Meaning | Action |
|---|---|---|
| `RUNNING` | Remote still training (the Mac-reboot case) | **Adopt:** `spawn_supervisor(task_id, adopt=True)`. No terminate, no requeue, no attempt burned. |
| `EXIT=<n>` | Remote finished during the downtime | **Adopt-finalise:** `spawn_supervisor(task_id, adopt=True)`; the adopt supervisor's first `check_exit` returns `exited` and it finalises to done/failed with the real `<n>`. No rerun. |
| `LOST` | No live PID and no exit file: genuinely gone | **Today's behaviour, preserved:** best-effort `build_terminate_command` (a no-op when nothing is there) + `_requeue_or_abandon`. |
| SSH error / timeout | Worker unreachable: *inconclusive* | **No-op this tick.** Leave the task in `running/`; re-probe next tick. Requeue happens only via the existing worker-health path once the worker trips `down_after_fails` and `_recover_on_up` (`daemon.py:640`) handles it on the DOWN to UP transition. |

The `EXIT=<n>` branch routes through an adopt supervisor rather than finalising inline in the daemon, so the existing finalisation machinery (queue transition, `on_success`/`on_failure` hooks, `campaign_completed` notification) fires through its single owner in `supervisor._finalize`.

### 4.2 Supervisor: adopt mode

Add an `adopt` parameter to `spawn_supervisor` (which appends `--adopt` to the spawned `odysseus supervise <task_id>` argv) and an `--adopt` flag to the `supervise` CLI. The adopt path is a thin variant of `supervise()` (`supervisor.py:301`):

1. Read the existing `SupervisorState` via `read_state`. If it is absent or unreadable, refuse adopt and return a sentinel so the daemon falls back to the `LOST` branch (terminate + requeue). Adopt requires a known `remote_pid`.
2. Re-resolve secrets and the `Task` as today (the task YAML is still in `running/`).
3. **Skip `launch_remote`.** Instead call `_attach_tail(worker=state.worker, task_id=task_id, remote_pid=state.remote_pid, on_wandb_url=lambda url: _on_wandb_url(...))`.
4. Re-`write_state` with `supervisor_pid=os.getpid()` and the **original `started_at` preserved** (so dashboard runtime and ETA stay continuous), `frozen=False`.
5. **Do not fire the `on_start` hook** (this is a resume, not a start).
6. Enter `_monitor` unchanged, then `stop_tail` and `_finalize` exactly as the normal path.

`supervise(..., adopt=True)` reuses every existing helper (`_monitor`, `_finalize`, `cleanup_all`); only steps 1 and 3 differ from a fresh launch.

### 4.3 Single-writer and the double-spawn race

The single-writer invariant (`daemon.py` owns `queued/ ↔ running/`; each supervisor owns its own `running/ → done|failed|queued`) is unchanged. Adopt does not introduce a new writer; it replaces a dead supervisor with a live one for a task already in `running/`.

The one race to close: between the tick that spawns the adopt supervisor and the tick where the new pidfile is live, `iter_states` still yields the old (dead-PID) state, so a naive next tick would flag it stale again and double-spawn. This is the same window the normal launch path already handles. The mitigation is to reuse it: `spawn_supervisor(adopt=True)` inherits `wait_for_pidfile_s`, so `_handle_stale_supervisor` blocks (bounded, like today's 30 s terminate) until the adopt child has written its pidfile with its live PID. The next `_refresh_running` then sees `pidfile_live` true and treats the task as a normal running task, not stale. No new placeholder logic is required, but the implementation must confirm the adopt child rewrites the state sidecar (step 4) before the wait returns.

### 4.4 Two implementation-time details

- **Log mirror direction.** Attach the adopt tail with `from_start=False` (`build_tail_command`, `ssh.py:85`) so the entire remote log is not re-dumped into `~/.odysseus/logs/<id>.log` on every reboot. Cost: lines written during the downtime are not back-filled into the Mac-side mirror; the complete log still lives on the worker at `/tmp/odysseus/<id>.log`. Accepted trade.
- **WandB / progress continuity.** Nothing to do on the dispatcher side: `wandb_run_url` is already stamped on the task YAML, and the exp-8 launcher reuses its WandB run id across attempts, so the dashboard line resumes on adopt.

## 5. Edge cases and safety

- **Latent duplicate-training bug fixed.** Today's unconditional best-effort terminate + requeue, when the worker is unreachable, can leave the remote alive *and* admit a requeued copy elsewhere, double-running a seed and clobbering its checkpoint. The "inconclusive to no-op" branch (section 4.1) removes this.
- **Worker reboot vs Mac reboot.** A worker reboot clears `/tmp/odysseus/`, so the probe returns `LOST` and the task requeues, which is correct. Only a Mac reboot yields `RUNNING`.
- **Frozen task across a Mac reboot.** A task that was `freeze`d (remote SIGSTOP) before the reboot: the probe still reports `RUNNING` (a stopped process is alive), so it is adopted. The new supervisor reads `frozen` from the persisted state; the implementation must preserve and honour the frozen flag on adopt rather than silently resuming a frozen run. (Confirm during implementation; covered by a test.)
- **Attempts counter.** A `RUNNING` adopt must not increment `attempts`. Only the `LOST` requeue path touches it, as today.
- **Idempotent finalisation.** If the remote exits between the daemon's probe and the adopt supervisor attaching, `_monitor`'s first `check_exit` catches `exited` and finalises with the real code. No window where the task is silently dropped.

## 6. Affected files

- `src/odysseus/daemon.py`: rewrite `_handle_stale_supervisor` into probe-then-decide; add the inconclusive no-op branch.
- `src/odysseus/supervisor.py`: add `adopt` to `spawn_supervisor`; add the adopt branch to `supervise`; ensure state is rewritten with preserved `started_at` and honoured `frozen`.
- `src/odysseus/runner.py`: extract the `ProbeResult` parse so the daemon can reuse it; confirm `_attach_tail` is usable standalone for adopt.
- `src/odysseus/cli.py`: add the hidden `--adopt` flag to `supervise`.
- `src/odysseus/ssh.py`: no change expected (`build_probe_command`, `build_tail_command` already sufficient); confirm only.
- `tests/`: see section 7.

## 7. Testing

odysseus tests use real tmp dirs (no mocked filesystem), so the probe is the only thing to fake. Make the probe injectable (or patch the `subprocess.run` boundary) and cover:

1. Stale supervisor + probe `RUNNING` → an adopt supervisor is spawned; task stays in `running/`; no terminate is issued; `attempts` unchanged.
2. Stale + probe `EXIT=0` → task finalises to `done/` with exit 0; no rerun.
3. Stale + probe `EXIT=<nonzero>` → finalises to `failed/` (or requeue per existing `retry.classify`), no rerun.
4. Stale + probe `LOST` → terminate + requeue (regression guard on today's behaviour).
5. Stale + probe SSH error → no-op; task remains in `running/`; nothing requeued or terminated.
6. `supervise(..., adopt=True)` unit test: skips `launch_remote`, calls `_attach_tail` with the persisted `remote_pid`, preserves `started_at`, does not fire `on_start`, runs `_monitor`, finalises.
7. Adopt of a `frozen` task preserves the frozen flag.

## 8. Rollout

1. Implement in `odysseus/`.
2. `.venv/bin/pytest` green; `black + isort + flake8` clean.
3. `uv tool install --from . odysseus --reinstall`.
4. Restart the daemon launchd service to pick up the new code (`launchctl unload`/`load com.ivantha.odysseus.plist`). The currently-running exp-8 supervisors are unaffected by the reinstall; re-adoption only changes behaviour on the next supervisor-death event.
5. Optional GitHub tracking issue on `ATLAS-RL/odysseus`.
6. Research-log note when it lands (per atlas-rl workflow).

Validation of the real path (after install): pick a low-stakes task, kill its supervisor process on the Mac while leaving the remote running, and confirm the daemon adopts it on the next tick rather than killing it.

## 9. Open questions

None blocking. Two items flagged for implementation-time confirmation, both covered by tests: the exact mechanism for preserving the `frozen` flag on adopt (section 5), and confirming `_attach_tail` needs no signature change to be called from the adopt path (section 6).
