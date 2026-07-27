#!/usr/bin/env python3
"""Clean Transition Step 5: Additional 10 seeds at 100k.

Runs 10 new seeds to supplement the 10 from Step 4.
Uses a separate experiment name to avoid cache issues.
Results will be combined with Step 4 for 20-seed statistical analysis.

PUBLISH if: Combined 20-seed Wilcoxon p < 0.05, Cohen's d > 0.3.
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

# 10 new seeds (different from Step 4)
SEEDS = [1111, 2222, 3333, 4444, 5555, 6666, 7777, 8888, 11111, 22222]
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


def _combined_statistical_tests() -> None:
    """Combine Step 4 + Step 5 results and run statistical tests."""
    from scipy import stats

    step4_path = Path("tmp/ct_step4_scale100k/results.json")
    step5_path = Path("tmp/ct_step5_extra_seeds/results.json")

    if not step4_path.exists() or not step5_path.exists():
        logger.warning("Cannot run combined analysis: missing result files")
        return

    with open(step4_path) as f:
        step4 = json.load(f)
    with open(step5_path) as f:
        step5 = json.load(f)

    # Build combined per-condition results
    combined = {}
    for data in [step4, step5]:
        for cond in data["conditions"]:
            name = cond["condition"]
            if name not in combined:
                combined[name] = []
            combined[name].extend([r["eval_success_rate"] for r in cond["seed_results"]])

    baseline = combined.get("Full Perception")
    if baseline is None:
        logger.error("No baseline found")
        return

    logger.info("Combined statistical tests (20 seeds)", n_seeds=len(baseline))
    for name, values in combined.items():
        if name == "Full Perception":
            continue
        treatment = values
        # Wilcoxon signed-rank test (unpaired since different seeds)
        stat, p_val = stats.mannwhitneyu(treatment, baseline, alternative="greater")
        # Cohen's d (independent samples)
        pooled_std = np.sqrt(
            ((len(treatment) - 1) * np.var(treatment, ddof=1)
             + (len(baseline) - 1) * np.var(baseline, ddof=1))
            / (len(treatment) + len(baseline) - 2)
        )
        d = (np.mean(treatment) - np.mean(baseline)) / (pooled_std + 1e-8)
        # Bootstrap CI of difference in means
        rng = np.random.default_rng(42)
        boot_diffs = []
        for _ in range(10000):
            t_sample = rng.choice(treatment, size=len(treatment), replace=True)
            b_sample = rng.choice(baseline, size=len(baseline), replace=True)
            boot_diffs.append(np.mean(t_sample) - np.mean(b_sample))
        ci_lo, ci_hi = np.percentile(boot_diffs, [2.5, 97.5])

        publishable = p_val < 0.05 and abs(d) > 0.3

        logger.info(
            f"  {name}",
            n_treatment=len(treatment),
            n_baseline=len(baseline),
            mean_treatment=f"{np.mean(treatment):.1%}",
            mean_baseline=f"{np.mean(baseline):.1%}",
            mean_diff=f"{np.mean(treatment) - np.mean(baseline):+.1%}",
            mann_whitney_p=f"{p_val:.4f}",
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
        experiment_name="ct_step5_extra_seeds",
    )

    # Run combined analysis
    _combined_statistical_tests()


if __name__ == "__main__":
    main()
