"""Smoke test — sanity-checks the import graph; runs random_search on MockEvaluator.

No JAX/Craftax/GPU required.
"""

from __future__ import annotations

import importlib
import sys

MODULES = [
    "exp5",
    "exp5.baselines.ga",
    "exp5.baselines.random_search",
    "exp5.baselines.bayesian_opt",
    "exp5.baselines.cma_es",
    "exp5.baselines.extrinsic_only",
    "exp5.baselines.uniform",
    "exp5.baselines.hand_tuned",
    "exp5.baselines._common",
    "exp5.baselines._fixed_points",
    "exp5.design_spaces.base",
    "exp5.design_spaces.reward_weights",
    "exp5.design_spaces.sensory_schedules",
    "exp5.design_spaces.joint",
    "exp5.evaluation.mock",
    "exp5.sensory.schedule",
    "exp5.sensory.wrapper",
    "exp5.sensory.conditions",
]


def main() -> int:
    for m in MODULES:
        importlib.import_module(m)
        print(f"  ok: {m}")

    # Functional smoke on 18-D joint space.
    from exp5.baselines.random_search import optimize as rs_optimize
    from exp5.design_spaces.joint import JointDesignSpace
    from exp5.evaluation.mock import MockEvaluator

    space = JointDesignSpace()
    mock = MockEvaluator(dimensionality=space.dimensionality, seed=42)
    result = rs_optimize(mock, space, budget=8, seed=42)

    assert result.dimensionality == 18, f"dim mismatch: {result.dimensionality}"
    assert result.n_evaluations == 8, f"eval count mismatch: {result.n_evaluations}"
    assert result.best_x.shape == (18,)
    # Decode to show the joint pipeline works end-to-end.
    chromosome, schedule = space.decode(result.best_x)
    print()
    print("  random_search on JointDesignSpace (18-D), budget=8:")
    print(f"    best_fitness = {result.best_fitness:.4f}")
    print(f"    best_x[:5]   = {[round(v, 3) for v in result.best_x[:5]]} (reward)")
    print(f"    best_x[5:]   = {[round(v, 3) for v in result.best_x[5:]]} (sensory)")
    print(f"    decoded chromosome: {chromosome.to_array()}")
    print(
        f"    decoded sensory:    "
        f"blur_sigma={schedule.blur_start_sigma:.2f}→{schedule.blur_end_sigma:.2f}, "
        f"resolution={schedule.resolution_start:.1f}→{schedule.resolution_end:.1f}"
    )

    print()
    print("quick_test: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
