"""Phase 2 — BO-TPE over fovea hyperparameters.

Each BO trial trains 3 seeds in PARALLEL via dispatch.py (writing a per-trial
commands.txt), then reads back `results.json` files and returns mean fitness
to Optuna. The trial dispatch uses --max-per-worker 4 so 3 seeds run at the
same time, but Optuna itself is serial between trials.

48 TPE trials × 3 seeds = 144 training runs.

Dispatch (single invocation, from Mac):
    ssh ivantha-worker-1 -t tmux new -A -s exp3-phase2
    cd /home/ivantha/projects/exp-3-foveated-vision
    JAX_PLATFORM_NAME=cpu uv run python scripts/run_phase2_hp_search.py

The script stays resident and orchestrates all 48 trials.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import optuna

from exp3.design_spaces import FoveaDesignSpace

TOTAL_TIMESTEPS = 50000
N_TRIALS = 48
EVAL_SEEDS = [42, 123, 456]
DEVICE = "cuda"
MAX_PER_WORKER = 4
WORKER = "ivantha-worker-1"
DISPATCH_CMD = ["odysseus", "dispatch"]
PROJECT = "exp-3-foveated-vision"

TRIALS_LOG = Path("tmp/phase2/trials.jsonl")
TRIALS_LOG.parent.mkdir(parents=True, exist_ok=True)


def _dispatch_seeds_for_trial(trial_idx: int, decoded: dict) -> list:
    """Dispatch N seeds for one BO trial and return the per-seed results."""
    trial_name = f"trial_{trial_idx:03d}"
    commands_file = Path(f"tmp/phase2/{trial_name}/commands.txt")
    commands_file.parent.mkdir(parents=True, exist_ok=True)

    with open(commands_file, "w") as f:
        for seed in EVAL_SEEDS:
            cmd = (
                f"uv run python scripts/run_one.py "
                f"--phase phase2 --condition {trial_name} --seed {seed} "
                f"--gaze-policy learned --device {DEVICE} "
                f"--total-timesteps {TOTAL_TIMESTEPS} "
                f"--fovea-radius {decoded['fovea_radius']:.4f} "
                f"--base-blur {decoded['base_blur']:.4f} "
                f"--peripheral-blur {decoded['peripheral_blur']:.4f} "
                f"--gaze-loss-weight {decoded['gaze_loss_weight']:.6f} "
                f"--use-wandb true"
            )
            f.write(cmd + "\n")

    # Blocking dispatch — run all 3 seeds in parallel and wait.
    disp_log = Path(f"tmp/phase2/{trial_name}/dispatch.log")
    with open(disp_log, "w") as logf:
        proc = subprocess.run(
            [
                *DISPATCH_CMD,
                "--project",
                PROJECT,
                "--workers",
                WORKER,
                "--max-per-worker",
                str(MAX_PER_WORKER),
                "--commands-file",
                str(commands_file),
            ],
            stdout=logf,
            stderr=subprocess.STDOUT,
        )
    if proc.returncode != 0:
        raise RuntimeError(
            f"dispatch.py returned {proc.returncode} for trial {trial_idx}. " f"See {disp_log}."
        )

    # Load per-seed results
    results = []
    for seed in EVAL_SEEDS:
        result_path = Path(f"tmp/phase2/{trial_name}/seed_{seed:04d}/results.json")
        if not result_path.exists():
            raise RuntimeError(f"Missing {result_path} after dispatch")
        with open(result_path) as f:
            results.append(json.load(f))
    return results


def make_objective():
    space = FoveaDesignSpace()

    def objective(trial: optuna.Trial) -> float:
        x = np.array([trial.suggest_float(f"x{i}", 0.0, 1.0) for i in range(space.dimensionality)])
        decoded = space.decode(x)
        trial_idx = trial.number + 1
        print(f"\n[phase2] trial {trial_idx}/{N_TRIALS} decoded={decoded}")

        t0 = time.time()
        seed_results = _dispatch_seeds_for_trial(trial_idx, decoded)
        elapsed = time.time() - t0

        succ = [s["eval_success_rate"] for s in seed_results]
        rwd = [s["eval_avg_reward"] for s in seed_results]
        missing_eff = [i for i, s in enumerate(seed_results) if "eval_efficiency" not in s]
        if missing_eff:
            raise RuntimeError(
                f"[phase2] trial {trial_idx}: seed results lack 'eval_efficiency' "
                f"(indices {missing_eff}); trainer predates the audit-F7 fix — "
                "re-sync worker code before searching"
            )
        eff = [s["eval_efficiency"] for s in seed_results]
        mean_succ = float(np.mean(succ))
        mean_rwd = float(np.mean(rwd))
        mean_eff = float(np.mean(eff))
        normalized = float(np.clip(mean_rwd / 100.0, 0.0, 1.0))
        # Canonical composite (src/baselines/_common.py). The pre-2026-07-12 objective
        # was 0.4*succ + 0.3*succ + 0.3*norm — efficiency dropped, success double-
        # counted (audit F7); the 48-trial 2026-04-17 search ranked on that variant.
        fitness = 0.4 * mean_succ + 0.3 * mean_eff + 0.3 * normalized

        with open(TRIALS_LOG, "a") as f:
            f.write(
                json.dumps(
                    {
                        "trial": trial_idx,
                        "candidate": [float(v) for v in x],
                        "decoded": decoded,
                        "mean_success": mean_succ,
                        "mean_reward": mean_rwd,
                        "mean_efficiency": mean_eff,
                        "fitness": fitness,
                        "elapsed_s": elapsed,
                    }
                )
                + "\n"
            )
        print(
            f"[phase2] trial {trial_idx} done "
            f"success={mean_succ:.3f} reward={mean_rwd:.2f} eff={mean_eff:.3f} "
            f"fitness={fitness:.4f} elapsed={elapsed:.0f}s"
        )
        return fitness

    return objective


def main() -> None:
    os.makedirs("tmp/phase2", exist_ok=True)

    sampler = optuna.samplers.TPESampler(seed=0, n_startup_trials=8, multivariate=True)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    optuna.logging.set_verbosity(optuna.logging.INFO)

    # Resume if we've already logged some trials
    existing = 0
    if TRIALS_LOG.exists():
        with open(TRIALS_LOG) as f:
            for line in f:
                rec = json.loads(line)
                existing += 1
                x = np.array(rec["candidate"])
                fitness = rec["fitness"]
                distributions = {
                    f"x{i}": optuna.distributions.FloatDistribution(0.0, 1.0) for i in range(len(x))
                }
                study.add_trial(
                    optuna.trial.create_trial(
                        params={f"x{i}": float(x[i]) for i in range(len(x))},
                        distributions=distributions,
                        value=fitness,
                    )
                )
        print(f"[phase2] resumed with {existing} prior trials")

    remaining = N_TRIALS - existing
    if remaining <= 0:
        print(f"[phase2] all {N_TRIALS} trials already completed")
    else:
        print(f"[phase2] running {remaining} new trials")
        study.optimize(make_objective(), n_trials=remaining, gc_after_trial=True)

    best = study.best_trial
    out = {
        "best_trial_number": best.number,
        "best_value": best.value,
        "best_params": best.params,
    }
    with open("tmp/phase2/best.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\n[phase2] DONE")
    print(f"  best fitness = {best.value:.4f}")
    print(f"  best params = {best.params}")


if __name__ == "__main__":
    main()
