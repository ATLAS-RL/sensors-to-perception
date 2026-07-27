#!/usr/bin/env python3
"""Clean Transition Step 5: Expand to 20 seeds for statistical power (100k).

Step 4 showed +7pp improvement with medium effect size (d=0.38-0.40) but
p > 0.05 with 10 seeds. Expanding to 20 seeds to increase statistical power.

Runs both top-2 conditions + Full Perception with 20 seeds.
Resumability means the existing 10 seeds from Step 4 will be loaded from cache.

PUBLISH if: Wilcoxon p < 0.05, Cohen's d > 0.3.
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

from src.sensory.conditions import blur_color_absolute, blur_only_absolute, full_perception
from src.training.runner import ExperimentRunner
from src.utils.logging import get_logger, setup_logging

logger = get_logger(__name__)

# 20 seeds — first 10 are same as Step 4 (will be loaded from cache)
SEEDS = [42, 123, 456, 789, 1337, 2024, 3141, 4242, 5678, 9999,
         1111, 2222, 3333, 4444, 5555, 6666, 7777, 8888, 11111, 22222]
TOTAL_TIMESTEPS = 100000

WINNERS = [
    ("BlurColor @5000", blur_color_absolute, {"clearing_step": 5000,
                                               "total_timesteps": TOTAL_TIMESTEPS,
                                               "blur_sigma": 1.5, "color_alpha": 0.7},
     {"clear_buffer_at_step": 5000, "reset_rewards_at_step": 5000}),
    ("Blur @2500", blur_only_absolute, {"clearing_step": 2500,
                                         "total_timesteps": TOTAL_TIMESTEPS,
                                         "blur_sigma": 1.5},
     {"clear_buffer_at_step": 2500, "reset_rewards_at_step": 2500}),
]


def _statistical_tests(results_path: Path) -> None:
    """Run statistical tests on results."""
    from scipy import stats

    with open(results_path) as f:
        data = json.load(f)

    baseline = None
    treatments = []
    for cond in data["conditions"]:
        successes = [r["eval_success_rate"] for r in cond["seed_results"]]
        if cond["condition"] == "Full Perception":
            baseline = successes
        else:
            treatments.append((cond["condition"], successes))

    if baseline is None:
        logger.error("No baseline found in results")
        return

    logger.info("Statistical tests (vs Full Perception)", n_seeds=len(baseline))
    for name, treatment in treatments:
        # Wilcoxon signed-rank test
        try:
            stat, p_val = stats.wilcoxon(treatment, baseline)
        except ValueError:
            p_val = 1.0
        # Cohen's d (paired)
        diff = np.array(treatment) - np.array(baseline)
        d = np.mean(diff) / (np.std(diff, ddof=1) + 1e-8)
        # Bootstrap CI of difference
        rng = np.random.default_rng(42)
        boot_means = [rng.choice(diff, size=len(diff), replace=True).mean()
                      for _ in range(10000)]
        ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
        # Mean difference
        mean_diff = np.mean(treatment) - np.mean(baseline)

        publishable = p_val < 0.05 and abs(d) > 0.3

        logger.info(
            f"  {name}",
            mean_treatment=f"{np.mean(treatment):.1%}",
            mean_baseline=f"{np.mean(baseline):.1%}",
            mean_diff=f"{mean_diff:+.1%}",
            wilcoxon_p=f"{p_val:.4f}",
            cohens_d=f"{d:.3f}",
            ci_95=f"[{ci_lo:.3f}, {ci_hi:.3f}]",
            publishable="YES" if publishable else "NO",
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

    fp_sched, fp_mode = full_perception()
    conditions = [("Full Perception", fp_sched, fp_mode)]

    for name, cond_fn, cond_kwargs, clean_kwargs in WINNERS:
        s, m = cond_fn(**cond_kwargs)
        conditions.append((name, s, m, clean_kwargs))

    result = runner.run_experiment(
        conditions=conditions,
        seeds=SEEDS,
        # Use same experiment name as Step 4 to reuse cached results
        experiment_name="ct_step4_scale100k",
    )

    results_path = Path("tmp/ct_step4_scale100k/results.json")
    if results_path.exists():
        _statistical_tests(results_path)


if __name__ == "__main__":
    main()
