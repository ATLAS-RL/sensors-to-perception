"""Unit tests for the WandB progress helper.

The real ``wandb.Api`` is replaced with a fake that returns canned
``summary``/``config`` mappings. Network access is never attempted.
"""

from __future__ import annotations

import pytest

from odysseus import wandb_progress
from odysseus.wandb_progress import Progress, fetch_progress, parse_wandb_url


class _FakeRun:
    def __init__(self, summary: dict, config: dict):
        self.summary = summary
        self.config = config


class _FakeApi:
    def __init__(self, run: _FakeRun | Exception):
        self._run = run

    def run(self, path: str):  # noqa: D401 - duck-types wandb.Api
        if isinstance(self._run, Exception):
            raise self._run
        return self._run


def _patch_api(monkeypatch, fake: _FakeApi) -> None:
    """Install a stub wandb module so the import inside fetch_progress works."""
    import sys
    from types import SimpleNamespace

    monkeypatch.setitem(
        sys.modules,
        "wandb",
        SimpleNamespace(Api=lambda **_: fake),
    )


# ---------------------------------------------------------------------------
# parse_wandb_url
# ---------------------------------------------------------------------------


def test_parse_url_canonical():
    assert parse_wandb_url("https://wandb.ai/oshan/exp-2/runs/abc123") == (
        "oshan",
        "exp-2",
        "abc123",
    )


def test_parse_url_trailing_segment_tolerated():
    # WandB sometimes redirects to /overview etc. — match() ignores the suffix.
    assert parse_wandb_url("https://wandb.ai/team/proj/runs/xyz/overview") == (
        "team",
        "proj",
        "xyz",
    )


@pytest.mark.parametrize(
    "url",
    [
        "",
        None,
        "not a url",
        "https://example.com/runs/abc",
        "https://wandb.ai/only-entity",
    ],
)
def test_parse_url_rejects_malformed(url):
    assert parse_wandb_url(url) is None


# ---------------------------------------------------------------------------
# fetch_progress — happy path + early-return shortcuts
# ---------------------------------------------------------------------------


def test_fetch_happy_path(monkeypatch):
    _patch_api(
        monkeypatch,
        _FakeApi(
            _FakeRun(
                summary={"_step": 1500, "_runtime": 600.0},
                config={"train": {"total_steps": 10000}},
            )
        ),
    )
    cfg = {"total_key": "train.total_steps", "step_key": "_step", "runtime_key": "_runtime"}
    progress = fetch_progress("https://wandb.ai/o/p/runs/r", cfg)
    assert progress == Progress(step=1500, total=10000, runtime_s=600.0)


def test_fetch_default_step_and_runtime_keys(monkeypatch):
    """If only total_key is given, _step and _runtime are used by default."""
    _patch_api(
        monkeypatch,
        _FakeApi(_FakeRun(summary={"_step": 5, "_runtime": 1.5}, config={"max": 100})),
    )
    progress = fetch_progress("https://wandb.ai/o/p/runs/r", {"total_key": "max"})
    assert progress == Progress(step=5, total=100, runtime_s=1.5)


def test_fetch_flat_dotted_key_fallback(monkeypatch):
    """A literal ``train.total_steps`` flat key resolves before path-walking."""
    _patch_api(
        monkeypatch,
        _FakeApi(
            _FakeRun(
                summary={"_step": 1, "_runtime": 0.1},
                config={"train.total_steps": 7},
            )
        ),
    )
    progress = fetch_progress("https://wandb.ai/o/p/runs/r", {"total_key": "train.total_steps"})
    assert progress is not None
    assert progress.total == 7


def test_fetch_returns_none_for_no_url(monkeypatch):
    assert fetch_progress(None, {"total_key": "x"}) is None
    assert fetch_progress("", {"total_key": "x"}) is None


def test_fetch_returns_none_for_no_cfg(monkeypatch):
    assert fetch_progress("https://wandb.ai/o/p/runs/r", None) is None
    assert fetch_progress("https://wandb.ai/o/p/runs/r", {}) is None


def test_fetch_returns_none_for_missing_total_key(monkeypatch):
    assert fetch_progress("https://wandb.ai/o/p/runs/r", {"step_key": "_step"}) is None


# ---------------------------------------------------------------------------
# fetch_progress — failure modes
# ---------------------------------------------------------------------------


def test_fetch_returns_none_on_api_exception(monkeypatch):
    _patch_api(monkeypatch, _FakeApi(RuntimeError("network down")))
    assert fetch_progress("https://wandb.ai/o/p/runs/r", {"total_key": "max"}) is None


def test_fetch_returns_none_on_missing_summary_key(monkeypatch):
    _patch_api(
        monkeypatch,
        _FakeApi(_FakeRun(summary={"_runtime": 1.0}, config={"max": 100})),
    )
    assert fetch_progress("https://wandb.ai/o/p/runs/r", {"total_key": "max"}) is None


def test_fetch_returns_none_on_missing_config_key(monkeypatch):
    _patch_api(
        monkeypatch,
        _FakeApi(_FakeRun(summary={"_step": 1, "_runtime": 0.1}, config={})),
    )
    assert fetch_progress("https://wandb.ai/o/p/runs/r", {"total_key": "max"}) is None


def test_fetch_returns_none_on_zero_total(monkeypatch):
    _patch_api(
        monkeypatch,
        _FakeApi(_FakeRun(summary={"_step": 0, "_runtime": 0.0}, config={"max": 0})),
    )
    assert fetch_progress("https://wandb.ai/o/p/runs/r", {"total_key": "max"}) is None


def test_fetch_returns_none_on_non_numeric(monkeypatch):
    _patch_api(
        monkeypatch,
        _FakeApi(_FakeRun(summary={"_step": "lol", "_runtime": 0.0}, config={"max": 10})),
    )
    assert fetch_progress("https://wandb.ai/o/p/runs/r", {"total_key": "max"}) is None


def test_fetch_treats_missing_runtime_as_zero(monkeypatch):
    """Missing ``_runtime`` is OK — ETA just becomes 0 / disabled downstream."""
    _patch_api(
        monkeypatch,
        _FakeApi(_FakeRun(summary={"_step": 5}, config={"max": 100})),
    )
    progress = fetch_progress("https://wandb.ai/o/p/runs/r", {"total_key": "max"})
    assert progress == Progress(step=5, total=100, runtime_s=0.0)


def test_fetch_returns_none_when_wandb_sdk_missing(monkeypatch):
    """ImportError inside fetch_progress falls through cleanly."""
    import sys

    monkeypatch.setitem(sys.modules, "wandb", None)
    assert fetch_progress("https://wandb.ai/o/p/runs/r", {"total_key": "max"}) is None


# ---------------------------------------------------------------------------
# _dot_get
# ---------------------------------------------------------------------------


def test_dot_get_nested():
    assert wandb_progress._dot_get({"a": {"b": {"c": 7}}}, "a.b.c") == 7


def test_dot_get_flat_takes_precedence_when_present():
    """A literal flat key beats descent — supports Hydra's flatten_dict output."""
    assert wandb_progress._dot_get({"a.b": 1, "a": {"b": 2}}, "a.b") == 1


def test_dot_get_missing_returns_none():
    assert wandb_progress._dot_get({"a": {}}, "a.b") is None
    assert wandb_progress._dot_get(None, "x") is None
