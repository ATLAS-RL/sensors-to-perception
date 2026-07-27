"""Beta-coverage enlargement for exp-4 Phase 3 reeval.

Strengthening run for the CoRL 2026 paper. The Phase 3 reeval established the
emergent best-beta (beta=0) recheck at n=6 (= 3 base seeds {42, 123, 456}
crossed with 2 offsets {+10000, +20000}); beta=1e-5 and beta=1e-6 were also
enlarged at the same n=6. The paper claims a directional null for the emergent
arm at every beta tested. Reviewers will ask: "did you have power to detect
even a moderate emergent advantage at the secondary betas?"

This script enlarges beta=1e-5 and beta=1e-6 from n=6 to n=10 each by adding
2 new base seeds {789, 1337} crossed with the same 2 offsets, holding every
other knob constant. The new seeds pool with the Phase 3 reeval directly
because the condition name (e.g. `learned_b1e-05_off10000`) is reused.

Dispatch (worker-0 acceptable since exp-4 has no default_exclude_workers in
the odysseus project config):

    cd /Users/ivantha/workspace/atlas-rl/exp-4-emergent-foveation
    for beta_label in b1e-05 b1e-06; do
        for off_label in off10000 off20000; do
            odysseus enqueue-seeds --project exp-4-emergent-foveation \
                --campaign 2026-05-21_corl-beta-enlargement \
                --condition learned_${beta_label}_${off_label} \
                --seeds 0,1 --priority 7 \
                --cmd-template "uv run python scripts/run_beta_enlargement.py \
                    +beta_label=${beta_label} +off_label=${off_label} +bump_index={seed}"
        done
    done
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import hydra
from atlas_commons import campaign_dir
from omegaconf import DictConfig

from exp4.training.runner import ExperimentRunner

# Beta label -> numeric value. The labels mirror the Phase 3 reeval condition
# naming so the new seeds pool with the existing n=6 sample under one glob.
BETA_VALUES = {
    "b1e-05": 1e-5,
    "b1e-06": 1e-6,
}

# Offset label -> numeric offset. Reuses the Phase 3 paired-offset scheme.
OFFSET_VALUES = {
    "off10000": 10_000,
    "off20000": 20_000,
}

# New base seeds. Disjoint from the Phase 3 reeval bases {42, 123, 456}.
NEW_BASES = [789, 1337]

TOTAL_STEPS = 50_000
FINAL_EVAL_EPISODES = 50


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    for key in ("beta_label", "off_label", "bump_index"):
        if key not in cfg:
            raise SystemExit(
                f"Pass +{key}=<val>. Full example: "
                "uv run python scripts/run_beta_enlargement.py "
                "+beta_label=b1e-05 +off_label=off10000 +bump_index=0"
            )

    beta_label = str(cfg.beta_label)
    off_label = str(cfg.off_label)
    bump_index = int(cfg.bump_index)

    if beta_label not in BETA_VALUES:
        raise SystemExit(f"beta_label={beta_label} not in {sorted(BETA_VALUES)}")
    if off_label not in OFFSET_VALUES:
        raise SystemExit(f"off_label={off_label} not in {sorted(OFFSET_VALUES)}")
    if bump_index < 0 or bump_index >= len(NEW_BASES):
        raise SystemExit(f"bump_index={bump_index} out of range [0, {len(NEW_BASES) - 1}]")

    base = NEW_BASES[bump_index]
    offset = OFFSET_VALUES[off_label]
    seed = offset + base
    beta = BETA_VALUES[beta_label]

    cfg.training.total_timesteps = TOTAL_STEPS
    cfg.experiment.device = "cuda"

    # Match the Phase 3 reeval condition naming exactly. compute_stats.py globs
    # `learned_b1e-05_off*_seed_*` across all exp-4 campaigns, so the new seeds
    # pool with the existing n=6 sample automatically.
    condition = f"learned_{beta_label}_{off_label}"
    campaign = campaign_dir(description="corl-beta-enlargement")

    runner = ExperimentRunner(
        cfg=cfg,
        device=str(cfg.experiment.device),
        use_dummy_env=False,
        checkpoint_interval=10_000,
        checkpoint_eval_episodes=10,
        final_eval_episodes=FINAL_EVAL_EPISODES,
        use_wandb=bool(cfg.logging.use_wandb),
        wandb_project=cfg.logging.wandb_project,
        wandb_notes=(
            f"CoRL beta enlargement {beta_label} {off_label} "
            f"base={base} bump_index={bump_index} seed={seed}"
        ),
        wandb_tags=["beta-enlargement", beta_label, off_label, "corl-2026"],
        campaign=campaign,
        total_timesteps=TOTAL_STEPS,
    )

    runner.run_condition(
        name=condition,
        mask_policy="learned",
        mask_beta=beta,
        seeds=[seed],
        experiment_name="corl_beta_enlargement",
    )


if __name__ == "__main__":
    main()
