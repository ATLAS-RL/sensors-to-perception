#!/usr/bin/env python3
"""Clean Transition Step 9: 25k Confirmation (30 seeds).

At 25k, sensory curriculum shows +10-15pp advantage (Steps 1-2 with 3 seeds).
This experiment confirms the effect with 30 seeds for publication-quality
statistical power. Fine-grained checkpoints every 2,500 steps for smooth
learning curves.

3 conditions x 30 seeds = 90 runs at 25k steps:
  1. Full Perception (baseline)
  2. Blur @2500 Full Clean (best single-dim)
  3. Mild @2500 Full Clean (multi-dimensional)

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

from src.sensory.conditions import absolute_clearing, blur_only_absolute, full_perception
from src.training.runner import ExperimentRunner
from src.utils.logging import get_logger, setup_logging

logger = get_logger(__name__)

SEEDS = [42, 123, 456, 789, 1337, 2024, 3141, 4242, 5678, 9999,
         1111, 2222, 3333, 4444, 5555, 6666, 7777, 8888, 11111, 22222,
         100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
TOTAL_TIMESTEPS = 25000
CHECKPOINT_INTERVAL = 2500


def _compute_auc(checkpoint_evals: list) -> float:
    if not checkpoint_evals:
        return 0.0
    success_rates = [c["success_rate"] for c in checkpoint_evals]
    _trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
    return float(_trapz(success_rates) / (len(success_rates) - 1)) if len(success_rates) > 1 else success_rates[0]


def _statistical_tests(results_path: Path) -> None:
    from scipy import stats

    with open(results_path) as f:
        data = json.load(f)

    condition_data = {}
    for cond in data["conditions"]:
        name = cond["condition"]
        seed_data = {}
        for r in cond["seed_results"]:
            ckpts = r.get("checkpoint_evals", [])
            auc = _compute_auc(ckpts)
            ckpt_successes = [c["success_rate"] for c in ckpts]
            seed_data[r["seed"]] = {
                "auc": auc,
                "final_success": r["eval_success_rate"],
                "checkpoints": ckpt_successes,
            }
        condition_data[name] = seed_data

    baseline = condition_data.get("Full Perception")
    if baseline is None:
        logger.error("No baseline found")
        return

    logger.info("=" * 70)
    logger.info("25k CONFIRMATION ANALYSIS", n_seeds=len(baseline))
    logger.info("=" * 70)

    for name, treatment in condition_data.items():
        if name == "Full Perception":
            continue

        common_seeds = sorted(set(baseline.keys()) & set(treatment.keys()))
        n = len(common_seeds)
        if n < 3:
            continue

        bl_auc = np.array([baseline[s]["auc"] for s in common_seeds])
        tr_auc = np.array([treatment[s]["auc"] for s in common_seeds])
        bl_final = np.array([baseline[s]["final_success"] for s in common_seeds])
        tr_final = np.array([treatment[s]["final_success"] for s in common_seeds])

        # AUC comparison
        diff_auc = tr_auc - bl_auc
        try:
            stat, p_auc = stats.wilcoxon(diff_auc, alternative="greater")
        except ValueError:
            p_auc = 1.0
        d_auc = np.mean(diff_auc) / (np.std(diff_auc, ddof=1) + 1e-8)
        rng = np.random.default_rng(42)
        boot_auc = [rng.choice(diff_auc, size=len(diff_auc), replace=True).mean()
                    for _ in range(10000)]
        ci_lo_a, ci_hi_a = np.percentile(boot_auc, [2.5, 97.5])
        pub_auc = p_auc < 0.05 and abs(d_auc) > 0.3

        logger.info(
            f"AUC: {name}",
            mean_treatment_auc=f"{np.mean(tr_auc):.3f}",
            mean_baseline_auc=f"{np.mean(bl_auc):.3f}",
            mean_diff=f"{np.mean(diff_auc):+.3f}",
            wilcoxon_p=f"{p_auc:.4f}",
            cohens_d=f"{d_auc:.3f}",
            ci_95=f"[{ci_lo_a:.4f}, {ci_hi_a:.4f}]",
            publishable="YES" if pub_auc else "NO",
        )

        # Final success rate
        diff_final = tr_final - bl_final
        try:
            stat, p_final = stats.wilcoxon(diff_final, alternative="greater")
        except ValueError:
            p_final = 1.0
        d_final = np.mean(diff_final) / (np.std(diff_final, ddof=1) + 1e-8)
        pub_final = p_final < 0.05 and abs(d_final) > 0.3
        logger.info(
            f"Final: {name}",
            mean_treatment=f"{np.mean(tr_final):.1%}",
            mean_baseline=f"{np.mean(bl_final):.1%}",
            mean_diff=f"{np.mean(diff_final):+.1%}",
            wilcoxon_p=f"{p_final:.4f}",
            cohens_d=f"{d_final:.3f}",
            publishable="YES" if pub_final else "NO",
        )

        # Per-checkpoint analysis
        bl_ckpts = [baseline[s]["checkpoints"] for s in common_seeds]
        tr_ckpts = [treatment[s]["checkpoints"] for s in common_seeds]
        if bl_ckpts and tr_ckpts:
            n_ckpts = min(len(c) for c in bl_ckpts + tr_ckpts)
            logger.info(f"  Per-checkpoint (treatment - baseline):")
            for i in range(n_ckpts):
                bl_at_i = [c[i] for c in bl_ckpts if len(c) > i]
                tr_at_i = [c[i] for c in tr_ckpts if len(c) > i]
                if bl_at_i and tr_at_i:
                    diff_i = np.mean(tr_at_i) - np.mean(bl_at_i)
                    step = (i + 1) * CHECKPOINT_INTERVAL
                    try:
                        _, p_i = stats.wilcoxon(
                            np.array(tr_at_i) - np.array(bl_at_i),
                            alternative="greater"
                        )
                    except:
                        p_i = 1.0
                    sig = "*" if p_i < 0.05 else ""
                    logger.info(
                        f"    Step {step:>6d}: {diff_i:+.1%} (p={p_i:.3f}){sig}"
                    )

    logger.info("=" * 70)


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    setup_logging()
    cfg.training.total_timesteps = TOTAL_TIMESTEPS
    device = cfg.experiment.device

    runner = ExperimentRunner(
        cfg=cfg,
        output_dir="tmp",
        device=device,
        checkpoint_interval=CHECKPOINT_INTERVAL,
        checkpoint_eval_episodes=30,
        final_eval_episodes=100,
        use_ray=_RAY_ARGS.ray,
        num_gpus_per_task=_RAY_ARGS.gpus_per_task,
        ray_address=_RAY_ARGS.ray_address,
    )

    fp_sched, fp_mode = full_perception()
    conditions = [("Full Perception", fp_sched, fp_mode)]

    s1, m1 = blur_only_absolute(2500, TOTAL_TIMESTEPS, blur_sigma=1.5)
    conditions.append(("Blur @2500 Clean", s1, m1,
                       {"clear_buffer_at_step": 2500, "reset_rewards_at_step": 2500}))

    s2, m2 = absolute_clearing(2500, TOTAL_TIMESTEPS, "mild")
    conditions.append(("Mild @2500 Clean", s2, m2,
                       {"clear_buffer_at_step": 2500, "reset_rewards_at_step": 2500}))

    result = runner.run_experiment(
        conditions=conditions,
        seeds=SEEDS,
        experiment_name="ct_step9_25k_confirmation",
    )

    results_path = Path("tmp/ct_step9_25k_confirmation/results.json")
    if results_path.exists():
        _statistical_tests(results_path)


if __name__ == "__main__":
    main()
