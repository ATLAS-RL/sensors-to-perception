import shlex

from odysseus.ssh import (
    REMOTE_WORK_DIR,
    build_disk_probe_command,
    build_launch_command,
    build_probe_command,
    build_tail_command,
    build_terminate_command,
)

# ---------------------------------------------------------------------------
# Shared argv shape
# ---------------------------------------------------------------------------


def _assert_ssh_shell(argv, worker):
    """Every builder in this module returns the same outer ssh argv shape."""
    assert argv[:3] == ["ssh", "-o", "BatchMode=yes"]
    assert argv[3] == worker
    assert argv[4:6] == ["bash", "-lc"]
    assert len(argv) == 7
    # The final element is the shell-quoted remote one-liner.
    return argv[-1]


# ---------------------------------------------------------------------------
# build_launch_command
# ---------------------------------------------------------------------------


def test_build_launch_command_shape():
    argv = build_launch_command(
        "worker-1", "exp-5", "exp-5_bo_seed_0007", ".venv/bin/python scripts/run.py seed=7"
    )
    remote = _assert_ssh_shell(argv, "worker-1")
    # Unwrap shlex.quote — the remote itself is shell-quoted before being
    # passed to bash -lc.
    unquoted = shlex.split(remote)[0]

    assert f"mkdir -p {REMOTE_WORK_DIR}" in unquoted
    assert "cd /home/ivantha/projects/exp-5" in unquoted
    assert "setsid nohup bash -c" in unquoted
    # background + pidfile + stdout echo of pid
    assert "</dev/null" in unquoted
    assert "2>&1 &" in unquoted
    assert "pid=$!" in unquoted
    assert f"{REMOTE_WORK_DIR}/exp-5_bo_seed_0007.pid" in unquoted
    assert f"{REMOTE_WORK_DIR}/exp-5_bo_seed_0007.log" in unquoted
    assert f"{REMOTE_WORK_DIR}/exp-5_bo_seed_0007.exit" in unquoted
    # JAX prefix is load-bearing (avoids JAX/PyTorch GPU contention).
    assert "JAX_PLATFORM_NAME=cpu" in unquoted
    # PYTHONUNBUFFERED is load-bearing for the WandB URL sniffer: without
    # line-buffered stdout, Python block-buffers under setsid+log-redirect
    # and the wandb.ai URL never reaches the supervisor's drain in time.
    assert "PYTHONUNBUFFERED=1" in unquoted
    assert ".venv/bin/python scripts/run.py seed=7" in unquoted


def test_build_launch_command_clears_stale_exit_before_spawn():
    # Regression guard: task ids are reused across requeues and the probe
    # checks `.exit` first, so a leftover exit file from a prior attempt would
    # finalise the fresh attempt instantly and orphan the just-launched remote
    # process. The launch must `rm -f <task>.exit` BEFORE `setsid` spawns.
    argv = build_launch_command("worker-1", "exp-8", "exp-8_dreamer_seed_0123", "cmd")
    remote = shlex.split(argv[-1])[0]
    exit_path = f"{REMOTE_WORK_DIR}/exp-8_dreamer_seed_0123.exit"
    assert f"rm -f {exit_path}" in remote
    assert remote.index(f"rm -f {exit_path}") < remote.index("setsid")


def test_build_launch_command_uses_brace_group_not_subshell():
    # Brace group `{ ... }` is required so that $! survives in the caller's
    # context (subshells `( ... )` would hide it). This guards against future
    # refactors that swap braces for parens.
    argv = build_launch_command("w", "p", "t", "cmd")
    remote = shlex.split(argv[-1])[0]
    assert "{ setsid nohup" in remote
    assert remote.rstrip().endswith("; }")


def test_build_launch_command_escapes_project_and_task_id():
    argv = build_launch_command("w", "weird proj", "weird id", "cmd")
    remote = shlex.split(argv[-1])[0]
    assert "'weird proj'" in remote
    # The log and pid paths live in the outer shell, so task_id gets one layer
    # of single-quoting and appears as `/tmp/odysseus/'weird id'.pid`.
    assert f"{REMOTE_WORK_DIR}/'weird id'.pid" in remote
    assert f"{REMOTE_WORK_DIR}/'weird id'.log" in remote
    # The exit path lives inside the inner `bash -c '...'` blob, which is
    # itself shlex.quote'd — so its quoting is nested. Instead of checking the
    # exact escape sequence, unwrap both layers and confirm the inner bash
    # sees the correctly-quoted path.
    inner_start = remote.index("bash -c '") + len("bash -c ")
    # shlex.split with posix=True handles the nested escapes.
    inner = shlex.split(remote[inner_start:])[0]
    assert f"{REMOTE_WORK_DIR}/'weird id'.exit" in inner


# ---------------------------------------------------------------------------
# build_tail_command
# ---------------------------------------------------------------------------


def test_build_tail_command_follows_from_start():
    argv = build_tail_command("worker-1", "abc")
    remote = _assert_ssh_shell(argv, "worker-1")
    unquoted = shlex.split(remote)[0]
    assert unquoted == f"tail -n +1 -F {REMOTE_WORK_DIR}/abc.log"


def test_build_tail_command_from_current_end_for_reattach():
    # Reattach after a daemon restart uses -n 0 so the existing log mirror
    # on disk isn't duplicated.
    argv = build_tail_command("w", "abc", from_start=False)
    unquoted = shlex.split(argv[-1])[0]
    assert unquoted == f"tail -n 0 -F {REMOTE_WORK_DIR}/abc.log"


# ---------------------------------------------------------------------------
# build_probe_command
# ---------------------------------------------------------------------------


def test_build_probe_command_three_branches():
    argv = build_probe_command("w", "task42")
    remote = _assert_ssh_shell(argv, "w")
    unquoted = shlex.split(remote)[0]

    # All three outcomes expressible in stdout
    assert "echo EXIT=$(cat" in unquoted
    assert "echo RUNNING" in unquoted
    assert "echo LOST" in unquoted
    # Paths
    assert f"{REMOTE_WORK_DIR}/task42.exit" in unquoted
    assert f"{REMOTE_WORK_DIR}/task42.pid" in unquoted
    # Liveness check uses kill -0 against the pidfile contents
    assert "kill -0 $(cat" in unquoted


# ---------------------------------------------------------------------------
# build_terminate_command
# ---------------------------------------------------------------------------


def test_build_terminate_command_signals_process_group():
    argv = build_terminate_command("w", "t1")
    remote = _assert_ssh_shell(argv, "w")
    unquoted = shlex.split(remote)[0]
    # Leading minus on the pid argument → kill signals the whole pgid
    assert "kill -TERM -$(cat" in unquoted
    assert f"{REMOTE_WORK_DIR}/t1.pid" in unquoted


def test_build_terminate_command_accepts_custom_signal():
    argv = build_terminate_command("w", "t1", signal="KILL")
    unquoted = shlex.split(argv[-1])[0]
    assert "kill -KILL -$(cat" in unquoted


# ---------------------------------------------------------------------------
# build_disk_probe_command
# ---------------------------------------------------------------------------


def test_build_disk_probe_command_defaults_to_task_sidecars():
    argv = build_disk_probe_command("w", "task42")
    remote = _assert_ssh_shell(argv, "w")
    unquoted = shlex.split(remote)[0]
    assert "du -bc" in unquoted
    # Default paths cover the three artefacts the launch family writes.
    for ext in ("log", "pid", "exit"):
        assert f"{REMOTE_WORK_DIR}/task42.{ext}" in unquoted
    # Errors silenced + tail -1 strips per-file rows so stdout is one number.
    assert "2>/dev/null" in unquoted
    assert "tail -1" in unquoted


def test_build_disk_probe_command_accepts_custom_paths():
    argv = build_disk_probe_command("w", "task42", paths=["/data/cp/a", "/data/cp/b"])
    unquoted = shlex.split(argv[-1])[0]
    assert "/data/cp/a" in unquoted
    assert "/data/cp/b" in unquoted
    # When custom paths are supplied the defaults are NOT silently appended.
    assert f"{REMOTE_WORK_DIR}/task42.log" not in unquoted
