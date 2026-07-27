#!/usr/bin/env python3
"""Clean Transition Step 7: Multi-dimensional Reversal Demonstration.

Step 6 used blur-only degradation which is too mild to trigger the reversal.
The original reversal was observed with multi-dimensional degradation (all 4 dims).

This experiment uses absolute_clearing("mild") which degrades blur, resolution,
FOV, and color simultaneously — the same type of degradation that originally
caused the reversal at 100k steps.

4 conditions:
  1. Full Perception (baseline)
  2. Mild @2500 - NO cleaning (naive — reversal expected)
  3. Mild @2500 - Buffer clear only (partial fix)
  4. Mild @2500 - Full clean (buffer + rewards — reversal eliminated)

PUBLISH if: paired Wilcoxon p < 0.05 for condition 2 vs 4, Cohen's d > 0.3.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def _parse_ray_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--ray", action="store_true")
    parser.add_argument("--gpus-per-task", type=float, default=1.0)
    parser.add_argument("--ray-address", type=str, default="auto")
    args, remaining = parser.parse_known_args()
    sys.argv = sys.argv[:1] + remaining
    return args


_RAY_ARGS = _parse_ray_args()

import hydra
import numpy as np
from omegaconf import DictConfig

from src.sensory.conditions import absolute_clearing, full_perception
from src.training.runner import ExperimentRunner
from src.utils.logging import get_logger, setup_logging

logger = get_logger(__name__)

# 20 seeds
SEEDS = [42, 123, 456, 789, 1337, 2024, 3141, 4242, 5678, 9999,
         1111, 2222, 3333, 4444, 5555, 6666, 7777, 8888, 11111, 22222]
TOTAL_TIMESTEPS = 100000
CLEARING_STEP = 2500


def _statistical_tests(results_path: Path) -> None:
    """Run statistical tests on results."""
    from scipy import stats

    with open(results_path) as f:
        data = json.load(f)

    condition_data = {}
    for cond in data["conditions"]:
        name = cond["condition"]
        seed_results = {r["seed"]: r["eval_success_rate"] for r in cond["seed_results"]}
        condition_data[name] = seed_results

    baseline = condition_data.get("Full Perception")
    naive = condition_data.get("Mild @2500 Naive")
    buffer_only = condition_data.get("Mild @2500 Buffer Only")
    full_clean = condition_data.get("Mild @2500 Full Clean")

    if not all([baseline, naive, full_clean]):
        logger.error("Missing conditions in results")
        return

    common_seeds = sorted(set(baseline.keys()) & set(naive.keys()) & set(full_clean.keys()))
    n = len(common_seeds)

    bl_vals = np.array([baseline[s] for s in common_seeds])
    naive_vals = np.array([naive[s] for s in common_seeds])
    clean_vals = np.array([full_clean[s] for s in common_seeds])

    logger.info("=" * 60)
    logger.info("Statistical tests", n_seeds=n)
    logger.info(
        "Means",
        full_perception=f"{np.mean(bl_vals):.1%}",
        naive=f"{np.mean(naive_vals):.1%}",
        full_clean=f"{np.mean(clean_vals):.1%}",
    )

    def _paired_test(name, a_vals, b_vals, alternative="greater"):
        diff = a_vals - b_vals
        try:
            stat, p = stats.wilcoxon(diff, alternative=alternative)
        except ValueError:
            p = 1.0
        d = np.mean(diff) / (np.std(diff, ddof=1) + 1e-8)
        rng = np.random.default_rng(42)
        boot = [rng.choice(diff, size=len(diff), replace=True).mean()
                for _ in range(10000)]
        ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])
        publishable = p < 0.05 and abs(d) > 0.3
        logger.info(
            name,
            mean_diff=f"{np.mean(diff):+.1%}",
            wilcoxon_p=f"{p:.4f}",
            cohens_d=f"{d:.3f}",
            ci_95=f"[{ci_lo:.3f}, {ci_hi:.3f}]",
            publishable="YES" if publishable else "NO",
        )
        return p, d

    # PRIMARY: Full Clean vs Naive (does clean fix the reversal?)
    p1, d1 = _paired_test("PRIMARY: Full Clean vs Naive", clean_vals, naive_vals)

    # REVERSAL: Naive vs Baseline (does naive show reversal?)
    p2, d2 = _paired_test("REVERSAL: Naive vs Baseline", naive_vals, bl_vals, "less")

    # CLEAN vs BASELINE: Does clean transition beat baseline?
    p3, d3 = _paired_test("CLEAN vs BASELINE", clean_vals, bl_vals)

    # Buffer Only vs Naive
    if buffer_only:
        buf_vals = np.array([buffer_only[s] for s in common_seeds])
        _paired_test("Buffer Only vs Naive", buf_vals, naive_vals)
        _paired_test("Buffer Only vs Baseline", buf_vals, bl_vals)

    logger.info("=" * 60)


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    setup_logging()
    cfg.training.total_timesteps = TOTAL_TIMESTEPS
    device = cfg.experiment.device

    runner = ExperimentRunner(
        cfg=cfg,
        output_dir="tmp",
        device=device,
        checkpoint_interval=10000,
        checkpoint_eval_episodes=30,
        final_eval_episodes=100,
        use_ray=_RAY_ARGS.ray,
        num_gpus_per_task=_RAY_ARGS.gpus_per_task,
        ray_address=_RAY_ARGS.ray_address,
    )

    # Build conditions
    fp_sched, fp_mode = full_perception()
    conditions = [("Full Perception", fp_sched, fp_mode)]

    # All 3 treatment conditions use the same schedule but different cleaning
    sched, mode = absolute_clearing(CLEARING_STEP, TOTAL_TIMESTEPS, "mild")

    # Naive: no cleaning
    conditions.append(("Mild @2500 Naive", sched, mode))

    # Buffer only: clear buffer at transition
    conditions.append(("Mild @2500 Buffer Only", sched, mode,
                       {"clear_buffer_at_step": CLEARING_STEP}))

    # Full clean: buffer + reward reset
    conditions.append(("Mild @2500 Full Clean", sched, mode,
                       {"clear_buffer_at_step": CLEARING_STEP,
                        "reset_rewards_at_step": CLEARING_STEP}))

    result = runner.run_experiment(
        conditions=conditions,
        seeds=SEEDS,
        experiment_name="ct_step7_multidim_reversal",
    )

    results_path = Path("tmp/ct_step7_multidim_reversal/results.json")
    if results_path.exists():
        _statistical_tests(results_path)


if __name__ == "__main__":
    main()
