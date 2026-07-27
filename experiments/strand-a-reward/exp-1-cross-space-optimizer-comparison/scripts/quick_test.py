"""Smoke test — verifies the import graph is sane without requiring JAX/Craftax."""

import importlib

MODULES = [
    "exp1",
    "exp1.baselines.ga",
    "exp1.baselines.random_search",
    "exp1.baselines.bayesian_opt",
    "exp1.baselines.cma_es",
    "exp1.baselines.extrinsic_only",
    "exp1.baselines.uniform",
    "exp1.baselines.hand_tuned",
    "exp1.design_spaces.base",
    "exp1.design_spaces.reward_weights",
]

if __name__ == "__main__":
    for m in MODULES:
        importlib.import_module(m)
        print(f"ok: {m}")
