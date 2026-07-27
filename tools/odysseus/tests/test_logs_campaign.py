"""Tests for `odysseus logs --campaign` multiplexed log follow."""

from __future__ import annotations

import argparse
import io
import threading
import time
from contextlib import redirect_stdout
from pathlib import Path

from odysseus import cli
from odysseus import config as cfg
from odysseus.models import Task
from odysseus.queue import Queue


def _setup(tmp_path, monkeypatch) -> Queue:
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    cfg.ensure_home()
    return Queue(cfg.queue_root())


def _claim_and_write(queue: Queue, task_id: str, lines: list[str]) -> Path:
    queue.claim(task_id, worker="w0")
    log_path = queue.log_path(task_id)
    with log_path.open("a", encoding="utf-8") as f:
        for line in lines:
            f.write(line)
            f.flush()
    return log_path


def test_logs_campaign_multiplexes_and_exits_on_empty(tmp_path, monkeypatch):
    queue = _setup(tmp_path, monkeypatch)
    # Two tasks in the same campaign.
    t1 = Task.new(project="p", command="c1", task_id="camp_task1", campaign_id="C")
    t2 = Task.new(project="p", command="c2", task_id="camp_task2", campaign_id="C")
    queue.enqueue(t1)
    queue.enqueue(t2)
    _claim_and_write(queue, t1.id, ["hello from t1\n"])
    _claim_and_write(queue, t2.id, ["hello from t2\n"])

    args = argparse.Namespace(campaign="C", from_end=False)
    buf = io.StringIO()

    holder: dict[str, int] = {}

    def _runner():
        with redirect_stdout(buf):
            holder["rc"] = cli._cmd_logs_campaign(args)

    t = threading.Thread(target=_runner, daemon=True)
    t.start()

    # Give the multiplexer time to ingest both initial streams.
    time.sleep(0.4)
    # Append more text to t1 — the follower should pick it up.
    with queue.log_path(t1.id).open("a", encoding="utf-8") as f:
        f.write("later line on t1\n")
        f.flush()
    time.sleep(0.6)

    # Finish both tasks so the campaign empties — the follower should exit.
    queue.complete(t1.id, 0)
    queue.complete(t2.id, 0)

    t.join(timeout=5.0)
    assert not t.is_alive(), "multiplexer did not exit after campaign emptied"
    assert holder["rc"] == 0

    out = buf.getvalue()
    assert "[camp_task1] hello from t1" in out
    assert "[camp_task2] hello from t2" in out
    assert "[camp_task1] later line on t1" in out


def test_logs_campaign_missing_campaign_returns_1(tmp_path, monkeypatch, capsys):
    _setup(tmp_path, monkeypatch)
    args = argparse.Namespace(campaign="no-such", from_end=False)
    rc = cli._cmd_logs_campaign(args)
    assert rc == 1
    err = capsys.readouterr().err
    assert "no-such" in err


def test_logs_campaign_picks_up_new_task_mid_session(tmp_path, monkeypatch):
    queue = _setup(tmp_path, monkeypatch)
    t1 = Task.new(project="p", command="c1", task_id="mid_t1", campaign_id="MID")
    queue.enqueue(t1)
    _claim_and_write(queue, t1.id, ["first task\n"])

    args = argparse.Namespace(campaign="MID", from_end=False)
    buf = io.StringIO()
    holder: dict[str, int] = {}

    def _runner():
        with redirect_stdout(buf):
            holder["rc"] = cli._cmd_logs_campaign(args)

    t = threading.Thread(target=_runner, daemon=True)
    t.start()
    time.sleep(0.4)

    # Admit a second task mid-stream.
    t2 = Task.new(project="p", command="c2", task_id="mid_t2", campaign_id="MID")
    queue.enqueue(t2)
    _claim_and_write(queue, t2.id, ["second task line\n"])
    time.sleep(0.8)

    queue.complete(t1.id, 0)
    queue.complete(t2.id, 0)
    t.join(timeout=5.0)
    assert not t.is_alive()
    out = buf.getvalue()
    assert "[mid_t1] first task" in out
    assert "[mid_t2] second task line" in out
