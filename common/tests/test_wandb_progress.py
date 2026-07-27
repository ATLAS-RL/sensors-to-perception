"""Unit tests for ``atlas_commons.runtime.wandb.make_logged_eval_fn``.

The helper wraps each ``eval_fn`` invocation with ``wandb_run.log({...}, step=N)``
so the odysseus dashboard's wandb-derived progress bar advances during a run.
These tests use a stub run that records ``.log()`` calls; no live wandb traffic.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from atlas_commons.runtime import make_logged_eval_fn


class _StubRun:
    """Records calls to .log() in the order they happen."""

    def __init__(self) -> None:
        self.calls: List[Tuple[dict, int]] = []

    def log(self, data: dict, step: int) -> None:
        self.calls.append((dict(data), step))


class _StubResult:
    def __init__(self, fitness: float, success_rate: float) -> None:
        self._fitness = fitness
        self.success_rate = success_rate

    def compute_fitness(self) -> float:
        return self._fitness


def _extract(r: _StubResult) -> Dict[str, Any]:
    return {"fitness": float(r.compute_fitness()), "success_rate": float(r.success_rate)}


def _make_inner(values):
    iterator = iter(values)

    def inner(_x: Any) -> _StubResult:
        return next(iterator)

    return inner


def test_wrapper_emits_one_log_per_eval():
    run = _StubRun()
    inner = _make_inner([_StubResult(0.10, 0.20), _StubResult(0.40, 0.50)])
    counter = [0]

    logged = make_logged_eval_fn(inner, run, counter, extract=_extract, extra={"fidelity": "high"})
    logged("a")
    logged("b")

    assert len(run.calls) == 2
    assert run.calls[0][1] == 1
    assert run.calls[1][1] == 2
    assert run.calls[0][0]["eval_idx"] == 1
    assert run.calls[0][0]["fitness"] == 0.10
    assert run.calls[0][0]["success_rate"] == 0.20
    assert run.calls[0][0]["fidelity"] == "high"
    assert counter[0] == 2


def test_wrapper_returns_inner_result_unchanged():
    """The wrapper must not mutate the result it forwards to the optimizer."""
    run = _StubRun()
    expected = _StubResult(0.7, 0.8)
    inner = _make_inner([expected])
    counter = [0]

    logged = make_logged_eval_fn(inner, run, counter, extract=_extract)
    actual = logged("chromo")

    assert actual is expected


def test_shared_counter_keeps_step_monotonic_across_wrappers():
    """Multi-fidelity baselines interleave high+low calls; wandb requires a
    monotonically-increasing ``step=`` so both wrappers MUST share one counter."""
    run = _StubRun()
    counter = [0]

    inner_high = _make_inner([_StubResult(0.5, 0.6), _StubResult(0.9, 0.95)])
    inner_low = _make_inner([_StubResult(0.1, 0.2), _StubResult(0.3, 0.4)])

    high = make_logged_eval_fn(
        inner_high, run, counter, extract=_extract, extra={"fidelity": "high"}
    )
    low = make_logged_eval_fn(inner_low, run, counter, extract=_extract, extra={"fidelity": "low"})

    high("c1")
    low("c2")
    high("c3")
    low("c4")

    steps = [step for _, step in run.calls]
    assert steps == [1, 2, 3, 4]
    fidelities = [data["fidelity"] for data, _ in run.calls]
    assert fidelities == ["high", "low", "high", "low"]
    assert counter[0] == 4


def test_counter_starts_from_zero_so_first_step_is_one():
    """wandb step=0 is reserved for some SDK paths; first eval should be step=1."""
    run = _StubRun()
    counter = [0]
    logged = make_logged_eval_fn(
        _make_inner([_StubResult(0.5, 0.5)]), run, counter, extract=_extract
    )
    logged("only")
    assert run.calls[0][1] == 1


def test_none_run_is_transparent_passthrough():
    """A disabled run (None) must forward the result and log nothing."""
    expected = _StubResult(0.5, 0.5)
    counter = [0]
    logged = make_logged_eval_fn(_make_inner([expected]), None, counter, extract=_extract)
    actual = logged("only")
    assert actual is expected
    assert counter[0] == 1
