#!/usr/bin/env python3
"""Clean Transition Step 6: Demonstrate Reversal + Clean Fix.

The key publishable comparison: naive sensory transition REVERSES at 100k,
but clean transition (buffer clear + reward reset) eliminates the reversal.

4 conditions:
  1. Full Perception (baseline)
  2. Blur @2500 - NO cleaning (naive transition — expected to show reversal)
  3. Blur @2500 - Buffer clear only (partial fix)
  4. Blur @2500 - Full clean (buffer + rewards — expected to prevent reversal)

The primary statistical test is condition 2 vs condition 4 (paired).
The story: "naive curriculum reverses; clean transition prevents it."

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

from src.sensory.conditions import blur_only_absolute, full_perception
from src.training.runner import ExperimentRunner
from src.utils.logging import get_logger, setup_logging

logger = get_logger(__name__)

# 20 seeds for statistical power
SEEDS = [42, 123, 456, 789, 1337, 2024, 3141, 4242, 5678, 9999,
         1111, 2222, 3333, 4444, 5555, 6666, 7777, 8888, 11111, 22222]
TOTAL_TIMESTEPS = 100000


CONDITIONS = [
    # Condition 1: Full Perception baseline
    ("Full Perception", blur_only_absolute,
     {"clearing_step": 1, "total_timesteps": TOTAL_TIMESTEPS, "blur_sigma": 0.0},
     {}),  # no-op schedule (sigma=0 = no blur)

    # Condition 2: Naive transition (NO cleaning — reversal expected)
    ("Blur @2500 Naive", blur_only_absolute,
     {"clearing_step": 2500, "total_timesteps": TOTAL_TIMESTEPS, "blur_sigma": 1.5},
     {}),  # NO buffer clear, NO reward reset

    # Condition 3: Buffer clear only (partial fix)
    ("Blur @2500 Buffer Only", blur_only_absolute,
     {"clearing_step": 2500, "total_timesteps": TOTAL_TIMESTEPS, "blur_sigma": 1.5},
     {"clear_buffer_at_step": 2500}),

    # Condition 4: Full clean transition (buffer + rewards)
    ("Blur @2500 Full Clean", blur_only_absolute,
     {"clearing_step": 2500, "total_timesteps": TOTAL_TIMESTEPS, "blur_sigma": 1.5},
     {"clear_buffer_at_step": 2500, "reset_rewards_at_step": 2500}),
]


def _statistical_tests(results_path: Path) -> None:
    """Run statistical tests on results."""
    from scipy import stats

    with open(results_path) as f:
        data = json.load(f)

    # Extract per-seed success rates by condition
    condition_data = {}
    for cond in data["conditions"]:
        name = cond["condition"]
        # Build seed -> success_rate mapping
        seed_results = {r["seed"]: r["eval_success_rate"] for r in cond["seed_results"]}
        condition_data[name] = seed_results

    baseline = condition_data.get("Full Perception")
    naive = condition_data.get("Blur @2500 Naive")
    buffer_only = condition_data.get("Blur @2500 Buffer Only")
    full_clean = condition_data.get("Blur @2500 Full Clean")

    if not all([baseline, naive, full_clean]):
        logger.error("Missing conditions in results")
        return

    # Get common seeds in order
    common_seeds = sorted(set(baseline.keys()) & set(naive.keys()) & set(full_clean.keys()))
    n = len(common_seeds)

    logger.info("Statistical tests", n_seeds=n)
    logger.info("=" * 60)

    # Build paired arrays
    bl_vals = np.array([baseline[s] for s in common_seeds])
    naive_vals = np.array([naive[s] for s in common_seeds])
    clean_vals = np.array([full_clean[s] for s in common_seeds])

    logger.info(
        "Means",
        full_perception=f"{np.mean(bl_vals):.1%}",
        naive=f"{np.mean(naive_vals):.1%}",
        full_clean=f"{np.mean(clean_vals):.1%}",
    )

    # PRIMARY TEST: Naive vs Full Clean (paired)
    diff_main = clean_vals - naive_vals
    try:
        stat, p_main = stats.wilcoxon(diff_main, alternative="greater")
    except ValueError:
        p_main = 1.0
    d_main = np.mean(diff_main) / (np.std(diff_main, ddof=1) + 1e-8)

    rng = np.random.default_rng(42)
    boot = [rng.choice(diff_main, size=len(diff_main), replace=True).mean()
            for _ in range(10000)]
    ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])
    publishable = p_main < 0.05 and abs(d_main) > 0.3

    logger.info(
        "PRIMARY: Full Clean vs Naive (paired)",
        mean_diff=f"{np.mean(diff_main):+.1%}",
        wilcoxon_p=f"{p_main:.4f}",
        cohens_d=f"{d_main:.3f}",
        ci_95=f"[{ci_lo:.3f}, {ci_hi:.3f}]",
        publishable="YES" if publishable else "NO",
    )

    # SECONDARY: Naive vs Baseline (does naive show reversal?)
    diff_rev = naive_vals - bl_vals
    try:
        stat, p_rev = stats.wilcoxon(diff_rev, alternative="less")
    except ValueError:
        p_rev = 1.0
    d_rev = np.mean(diff_rev) / (np.std(diff_rev, ddof=1) + 1e-8)
    logger.info(
        "REVERSAL CHECK: Naive vs Full Perception",
        mean_diff=f"{np.mean(diff_rev):+.1%}",
        wilcoxon_p=f"{p_rev:.4f}",
        cohens_d=f"{d_rev:.3f}",
    )

    # SECONDARY: Full Clean vs Baseline
    diff_clean_bl = clean_vals - bl_vals
    try:
        stat, p_clean = stats.wilcoxon(diff_clean_bl, alternative="greater")
    except ValueError:
        p_clean = 1.0
    d_clean = np.mean(diff_clean_bl) / (np.std(diff_clean_bl, ddof=1) + 1e-8)
    logger.info(
        "CLEAN vs BASELINE: Full Clean vs Full Perception",
        mean_diff=f"{np.mean(diff_clean_bl):+.1%}",
        wilcoxon_p=f"{p_clean:.4f}",
        cohens_d=f"{d_clean:.3f}",
    )

    # Buffer-only vs Naive
    if buffer_only:
        buf_vals = np.array([buffer_only[s] for s in common_seeds])
        diff_buf = buf_vals - naive_vals
        try:
            stat, p_buf = stats.wilcoxon(diff_buf, alternative="greater")
        except ValueError:
            p_buf = 1.0
        d_buf = np.mean(diff_buf) / (np.std(diff_buf, ddof=1) + 1e-8)
        logger.info(
            "Buffer Only vs Naive",
            mean_diff=f"{np.mean(diff_buf):+.1%}",
            wilcoxon_p=f"{p_buf:.4f}",
            cohens_d=f"{d_buf:.3f}",
        )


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

    # Build conditions using full_perception for the baseline
    fp_sched, fp_mode = full_perception()
    conditions = [("Full Perception", fp_sched, fp_mode)]

    for name, cond_fn, cond_kwargs, clean_kwargs in CONDITIONS[1:]:  # skip FP, already added
        s, m = cond_fn(**cond_kwargs)
        conditions.append((name, s, m, clean_kwargs))

    result = runner.run_experiment(
        conditions=conditions,
        seeds=SEEDS,
        experiment_name="ct_step6_reversal_demo",
    )

    results_path = Path("tmp/ct_step6_reversal_demo/results.json")
    if results_path.exists():
        _statistical_tests(results_path)


if __name__ == "__main__":
    main()
