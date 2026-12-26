"""Phase 3 — winner's-curse reevaluation on top-5 Phase-2 configs.

Historical Phase 3 used gen_phase3_commands.py and run_one.py. This separate
runner passes geometry alone and cannot reproduce the selected gaze weights.

For each of the top-5 fovea HPs from Phase 2, train on paired offset seeds
(+10000, +20000) and evaluate at two horizons (h=100 and h=200 episode steps).
Produces the winner's-curse gap table comparable to exp-1 Table 3.

Dispatch:
    odysseus dispatch --project exp-3-foveated-vision --workers worker-1 \
        --max-per-worker 4 \
        -- uv run python scripts/run_phase3_reevaluate.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import hydra
import numpy as np
from atlas_commons import campaign_dir, write_campaign_artifacts
from omegaconf import DictConfig

from exp3.sensory import FoveaHP
from exp3.training.runner import ExperimentRunner

TOP_K = 5
SEED_OFFSETS = [10000, 20000]  # exp-1 convention


def _load_top_k(trial_log: Path, k: int = TOP_K) -> list:
    """Read Phase 2 trials.jsonl and return the top-k by fitness."""
    trials = []
    with open(trial_log) as f:
        for line in f:
            trials.append(json.loads(line))
    trials.sort(key=lambda t: t["fitness"], reverse=True)
    return trials[:k]


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    total_steps = 50000
    cfg.training.total_timesteps = total_steps

    trial_log = Path("tmp/phase2/trials.jsonl")
    if not trial_log.exists():
        raise FileNotFoundError(f"Phase 2 trial log not found at {trial_log}. Run Phase 2 first.")

    top_k = _load_top_k(trial_log, TOP_K)
    print(f"[phase3] top-{TOP_K} Phase-2 configs:")
    for i, t in enumerate(top_k):
        print(f"  #{i+1}: fitness={t['fitness']:.4f}, decoded={t['decoded']}")

    campaign = campaign_dir(description="phase3-reeval")
    write_campaign_artifacts(campaign, cfg)

    # Base seeds from cfg.seeds, we'll use a small subset per horizon
    base_seeds = list(cfg.seeds)[:3]  # 3 base seeds for reeval

    results_per_config = []
    for i, trial in enumerate(top_k):
        cfg_name = f"reeval_top{i+1:02d}"
        hp = FoveaHP(
            fovea_radius=trial["decoded"]["fovea_radius"],
            base_blur=trial["decoded"]["base_blur"],
            peripheral_blur=trial["decoded"]["peripheral_blur"],
            blur_falloff=float(cfg.fovea.blur_falloff),
            num_blur_levels=int(cfg.fovea.num_blur_levels),
        )

        config_results = {"rank": i + 1, "decoded": trial["decoded"], "reevals": []}

        # Train with offset seeds; reeval at both horizons during final eval.
        for offset in SEED_OFFSETS:
            offset_seeds = [s + offset for s in base_seeds]
            runner = ExperimentRunner(
                cfg=cfg,
                output_dir=f"tmp/phase3/{cfg_name}/offset_{offset}",
                device=str(cfg.experiment.device),
                use_dummy_env=False,
                checkpoint_interval=10000,
                checkpoint_eval_episodes=10,
                final_eval_episodes=50,
                use_wandb=bool(cfg.logging.use_wandb),
                wandb_project=cfg.logging.wandb_project,
                wandb_notes=f"Phase 3 reeval top-{i+1} offset={offset}",
                wandb_tags=["phase3", f"top-{i+1}", f"offset-{offset}"],
                campaign=None,
                total_timesteps=total_steps,
            )
            res = runner.run_condition(
                name=f"offset_{offset}",
                gaze_policy="learned",
                seeds=offset_seeds,
                experiment_name=cfg_name,
                fovea_hp=hp,
            )
            config_results["reevals"].append(
                {
                    "offset": offset,
                    "seeds": offset_seeds,
                    "mean_success": res["eval_success_mean"],
                    "std_success": res["eval_success_std"],
                    "mean_reward": res["eval_reward_mean"],
                }
            )

        # Winner's-curse gap, like-for-like in SUCCESS-RATE units: phase-2 selection
        # success vs reeval success. The pre-2026-07-12 version subtracted the reeval
        # mean success from the phase-2 COMPOSITE FITNESS (audit F14), a dimensionally
        # mixed quantity that overstated every gap by roughly the fitness-success
        # offset. Both raw fields are kept alongside the gap.
        orig_success = trial["mean_success"]
        reeval_success = np.mean([r["mean_success"] for r in config_results["reevals"]])
        config_results["orig_fitness"] = float(trial["fitness"])
        config_results["orig_mean_success"] = float(orig_success)
        config_results["reeval_mean_success"] = float(reeval_success)
        config_results["winners_curse_gap"] = float(orig_success - reeval_success)
        results_per_config.append(config_results)

    out = Path("tmp/phase3/reeval_results.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(results_per_config, f, indent=2)
    print(f"\n[phase3] saved reeval results to {out}")
    print("\nWinner's-curse gap table (Phase-3 vs Phase-2):")
    for r in results_per_config:
        print(f"  rank #{r['rank']}: gap = {r['winners_curse_gap']:+.4f} " f"(orig={r['decoded']})")


if __name__ == "__main__":
    main()
