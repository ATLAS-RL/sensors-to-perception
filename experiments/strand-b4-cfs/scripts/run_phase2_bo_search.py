#!/usr/bin/env python3
"""Phase 2: Bayesian optimisation (TPE) over the 4-D cfs_coupled schedule HP space.

Each Optuna trial dispatches 3 seeds via `odysseus dispatch` (blocking), reads
the three results.json files, and returns the mean fitness.

Resumable: all trials are streamed to `trials.jsonl` in the campaign directory;
on restart, the study is re-populated from disk before scheduling new trials.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

try:
    import optuna
    from optuna.samplers import TPESampler
except ImportError:  # pragma: no cover - dep guard
    print("optuna is required for Phase 2", file=sys.stderr)
    raise

REPO_ROOT = Path(__file__).resolve().parents[1]


# Per-condition HP design spaces. Keyed by the --condition flag.
DIMENSIONS_BY_CONDITION = {
    "cfs_coupled": [
        {"name": "k", "low": 2.0, "high": 20.0, "scale": "linear"},
        {"name": "midpoint", "low": 0.1, "high": 0.9, "scale": "linear"},
        {"name": "freq_cutoff_end", "low": 0.5, "high": 1.0, "scale": "linear"},
        {"name": "coupling_phase", "low": -0.2, "high": 0.2, "scale": "linear"},
    ],
    "cfs_net": [
        {"name": "k", "low": 2.0, "high": 20.0, "scale": "linear"},
        {"name": "midpoint", "low": 0.1, "high": 0.9, "scale": "linear"},
        {"name": "kernel_radius_start", "low": 0.5, "high": 2.5, "scale": "linear"},
        {"name": "kernel_radius_end", "low": 2.5, "high": 5.0, "scale": "linear"},
    ],
    "cfs_input": [
        {"name": "k", "low": 2.0, "high": 20.0, "scale": "linear"},
        {"name": "midpoint", "low": 0.1, "high": 0.9, "scale": "linear"},
        {"name": "freq_cutoff_start", "low": 0.1, "high": 0.5, "scale": "linear"},
        {"name": "freq_cutoff_end", "low": 0.5, "high": 1.0, "scale": "linear"},
    ],
}


def _now_stamp() -> str:
    return _dt.datetime.now().strftime("%Y-%m-%d_%H-%M")


def _make_campaign_dir(description: str) -> Path:
    runs = REPO_ROOT / "runs"
    runs.mkdir(exist_ok=True)
    stamp = _now_stamp()
    existing = [d.name for d in runs.iterdir() if d.is_dir()]
    nnn = 1
    while any(f"{stamp}_{nnn:03d}-" in n for n in existing):
        nnn += 1
    d = runs / f"{stamp}_{nnn:03d}-phase2-{description}"
    d.mkdir()
    (d / "seeds").mkdir()
    (d / "trials").mkdir()
    return d


def _suggest_params(trial: optuna.Trial, dimensions: List[Dict]) -> Dict[str, float]:
    return {d["name"]: trial.suggest_float(d["name"], d["low"], d["high"]) for d in dimensions}


def _build_seed_command(
    worker_project_dir: str,
    condition: str,
    trial_idx: int,
    seed: int,
    output_dir: str,
    params: Dict[str, float],
    timesteps: int,
    device: str,
    wandb: bool,
) -> str:
    overrides = ",".join(f"{k}={v:.6f}" for k, v in params.items())
    cmd = (
        ".venv/bin/python scripts/run_one.py "
        f"--condition {condition} --seed {seed} "
        f'--output-dir "{output_dir}" '
        f"--total-timesteps {timesteps} --device {device} "
        f'--schedule-overrides "{overrides}"'
    )
    if wandb:
        cmd += " --wandb"
    # No leading cd: SSH wrapper cd's into the project dir; .venv/ is local.
    return cmd


ODYSSEUS_PY = Path.home() / ".local/share/uv/tools/odysseus/bin/python3"


def _dispatch_blocking(
    commands_file: Path,
    workers: str,
    max_per_worker: int,
    project: str = "exp-6-cortical-frequency-scaffolding",
) -> int:
    """Invoke the odysseus dispatch module directly — the `odysseus dispatch`
    CLI entry has a REMAINDER-vs-optional argparse quirk that rejects
    `--project`. Calling the module via its tool-venv python bypasses it.
    """
    if not ODYSSEUS_PY.exists():
        raise FileNotFoundError(
            f"odysseus tool python not found at {ODYSSEUS_PY}; is `odysseus` installed?"
        )
    cmd = [
        str(ODYSSEUS_PY),
        "-m",
        "odysseus.dispatch",
        "--project",
        project,
        "--workers",
        workers,
        "--max-per-worker",
        str(max_per_worker),
        "--commands-file",
        str(commands_file),
    ]
    rc = subprocess.run(cmd, check=False).returncode
    return rc


def _load_result_fitness(result_path: Path) -> float:
    with result_path.open() as f:
        data = json.load(f)
    return float(data.get("eval_fitness", 0.0))


def _load_prior_trials(trials_path: Path) -> List[Dict]:
    rows: List[Dict] = []
    if not trials_path.exists():
        return rows
    with trials_path.open() as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _replay_trials_into_study(
    study: optuna.Study, prior: List[Dict], dimensions: List[Dict]
) -> None:
    for p in prior:
        if "params" not in p or "fitness" not in p:
            continue
        trial = optuna.trial.create_trial(
            params=p["params"],
            distributions={
                d["name"]: optuna.distributions.FloatDistribution(d["low"], d["high"])
                for d in dimensions
            },
            value=float(p["fitness"]),
        )
        study.add_trial(trial)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=48)
    ap.add_argument("--seeds-per-trial", type=int, default=3)
    ap.add_argument("--timesteps", type=int, default=25000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", default="ivantha-worker-0")
    ap.add_argument("--max-per-worker", type=int, default=2)
    ap.add_argument(
        "--worker-project-dir",
        default="/mnt/mac/workspace/atlas-rl/exp-6-cortical-frequency-scaffolding",
    )
    ap.add_argument("--condition", default="cfs_net", choices=list(DIMENSIONS_BY_CONDITION.keys()))
    ap.add_argument("--description", default=None)
    ap.add_argument("--base-seeds", default="42,123,456")
    ap.add_argument("--wandb", action="store_true", default=True)
    ap.add_argument("--no-wandb", dest="wandb", action="store_false")
    ap.add_argument("--resume", default=None, help="existing campaign dir to resume")
    args = ap.parse_args()

    if args.description is None:
        args.description = f"bo-{args.condition.replace('_', '-')}"
    dimensions = DIMENSIONS_BY_CONDITION[args.condition]
    base_seeds = [int(s) for s in args.base_seeds.split(",")][: args.seeds_per_trial]

    if args.resume:
        campaign_dir = Path(args.resume)
        if not campaign_dir.exists():
            print(f"resume path {campaign_dir} missing", file=sys.stderr)
            return 2
    else:
        campaign_dir = _make_campaign_dir(args.description)
        # snapshot env + diff + config
        lock_src = REPO_ROOT / "uv.lock"
        if lock_src.exists():
            shutil.copy2(lock_src, campaign_dir / "env.lock")
        try:
            diff = subprocess.check_output(["git", "diff", "HEAD"], cwd=REPO_ROOT, text=True)
        except Exception:
            diff = ""
        (campaign_dir / "diff.patch").write_text(diff)
        (campaign_dir / "config.yaml").write_text(json.dumps(vars(args), indent=2) + "\n")

    trials_file = campaign_dir / "trials.jsonl"
    prior = _load_prior_trials(trials_file)

    study = optuna.create_study(
        direction="maximize",
        sampler=TPESampler(seed=0, n_startup_trials=8, multivariate=True),
    )
    _replay_trials_into_study(study, prior, dimensions)
    completed = len(study.trials)
    print(
        f"[phase2] condition={args.condition} campaign={campaign_dir.name} "
        f"resume_completed={completed} target_trials={args.trials}",
        flush=True,
    )

    def _objective(trial: optuna.Trial) -> float:
        params = _suggest_params(trial, dimensions)
        trial_idx = trial.number
        trial_dir = campaign_dir / "trials" / f"trial_{trial_idx:04d}"
        trial_dir.mkdir(parents=True, exist_ok=True)

        cmds: List[str] = []
        seed_out_dirs: List[Path] = []
        for seed in base_seeds:
            out_dir = (
                f"{args.worker_project_dir}/runs/{campaign_dir.name}/seeds/"
                f"trial{trial_idx:04d}_seed{seed:04d}"
            )
            seed_out_dirs.append(
                Path(campaign_dir) / "seeds" / f"trial{trial_idx:04d}_seed{seed:04d}"
            )
            cmds.append(
                _build_seed_command(
                    worker_project_dir=args.worker_project_dir,
                    condition=args.condition,
                    trial_idx=trial_idx,
                    seed=seed,
                    output_dir=out_dir,
                    params=params,
                    timesteps=args.timesteps,
                    device=args.device,
                    wandb=args.wandb,
                )
            )
        commands_file = trial_dir / "commands.txt"
        commands_file.write_text("\n".join(cmds) + "\n")

        t0 = time.time()
        rc = _dispatch_blocking(
            commands_file=commands_file,
            workers=args.workers,
            max_per_worker=args.max_per_worker,
        )
        elapsed = time.time() - t0

        fitnesses: List[float] = []
        for seed, out in zip(base_seeds, seed_out_dirs):
            rp = out / "results.json"
            if rp.exists():
                fitnesses.append(_load_result_fitness(rp))
            else:
                print(f"[trial {trial_idx}] MISSING {rp}", file=sys.stderr)
        if not fitnesses:
            fitness = 0.0
        else:
            fitness = float(np.mean(fitnesses))

        record = {
            "trial": trial_idx,
            "params": params,
            "seeds": base_seeds,
            "per_seed_fitness": fitnesses,
            "fitness": fitness,
            "elapsed_s": elapsed,
            "dispatch_rc": rc,
        }
        with trials_file.open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(
            f"[trial {trial_idx}] fitness={fitness:.4f} "
            f"(from {len(fitnesses)}/{len(base_seeds)} seeds) elapsed={elapsed:.1f}s",
            flush=True,
        )
        return fitness

    remaining = max(0, args.trials - completed)
    if remaining == 0:
        print("[phase2] target already met, nothing to do", flush=True)
        return 0
    study.optimize(_objective, n_trials=remaining)
    best = study.best_trial
    print(f"[phase2] best trial={best.number} fitness={best.value:.4f} params={best.params}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
