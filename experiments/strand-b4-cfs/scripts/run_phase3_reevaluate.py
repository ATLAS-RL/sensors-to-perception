#!/usr/bin/env python3
"""Phase 3: paired-offset winner's-curse reevaluation on the Phase-2 top-5.

Each top-ranked trial is retrained on n_base × n_offsets fresh seeds, and
the gap between its Phase-2 fitness and the mean reeval fitness is reported.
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

REPO_ROOT = Path(__file__).resolve().parents[1]


def _top_trials(trials_path: Path, top_k: int) -> List[Dict]:
    rows: List[Dict] = []
    with trials_path.open() as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
    rows.sort(key=lambda r: -float(r.get("fitness", 0.0)))
    return rows[:top_k]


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
    d = runs / f"{stamp}_{nnn:03d}-phase3-{description}"
    d.mkdir()
    (d / "seeds").mkdir()
    return d


def _build_cmd(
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
    return cmd


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase2-dir", required=True)
    ap.add_argument(
        "--condition",
        required=True,
        help="Condition name to use for reeval tasks — must match the "
        "condition that Phase 2 searched (e.g. cfs_net, cfs_input).",
    )
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--base-seeds", default="42,123,456")
    ap.add_argument("--offsets", default="10000,20000")
    ap.add_argument("--timesteps", type=int, default=25000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", default="ivantha-worker-0")
    ap.add_argument("--max-per-worker", type=int, default=2)
    ap.add_argument(
        "--worker-project-dir",
        default="/mnt/mac/workspace/atlas-rl/exp-6-cortical-frequency-scaffolding",
    )
    ap.add_argument("--wandb", action="store_true", default=True)
    ap.add_argument("--no-wandb", dest="wandb", action="store_false")
    ap.add_argument("--description", default="reeval-top5")
    args = ap.parse_args()

    phase2_dir = Path(args.phase2_dir)
    trials_jsonl = phase2_dir / "trials.jsonl"
    if not trials_jsonl.exists():
        print(f"[error] {trials_jsonl} not found", file=sys.stderr)
        return 2

    base_seeds = [int(s) for s in args.base_seeds.split(",")]
    offsets = [int(o) for o in args.offsets.split(",")]

    tops = _top_trials(trials_jsonl, args.top_k)

    campaign_dir = _make_campaign_dir(args.description)
    (campaign_dir / "config.yaml").write_text(json.dumps(vars(args), indent=2) + "\n")

    commands: List[str] = []
    seed_out_dirs: Dict[int, List[Path]] = {}
    for t in tops:
        trial_idx = int(t["trial"])
        seed_out_dirs[trial_idx] = []
        for offset in offsets:
            for base in base_seeds:
                seed = base + offset
                local_out = campaign_dir / "seeds" / f"trial{trial_idx:04d}_seed{seed:06d}"
                worker_out = (
                    f"{args.worker_project_dir}/runs/{campaign_dir.name}/seeds/"
                    f"trial{trial_idx:04d}_seed{seed:06d}"
                )
                seed_out_dirs[trial_idx].append(local_out)
                commands.append(
                    _build_cmd(
                        worker_project_dir=args.worker_project_dir,
                        condition=args.condition,
                        trial_idx=trial_idx,
                        seed=seed,
                        output_dir=worker_out,
                        params=t["params"],
                        timesteps=args.timesteps,
                        device=args.device,
                        wandb=args.wandb,
                    )
                )

    cmd_file = campaign_dir / "tasks.txt"
    cmd_file.write_text("\n".join(commands) + "\n")
    lock_src = REPO_ROOT / "uv.lock"
    if lock_src.exists():
        shutil.copy2(lock_src, campaign_dir / "env.lock")

    try:
        diff = subprocess.check_output(["git", "diff", "HEAD"], cwd=REPO_ROOT, text=True)
    except Exception:
        diff = ""
    (campaign_dir / "diff.patch").write_text(diff)

    print(
        f"[phase3] campaign={campaign_dir.name} total_runs={len(commands)} "
        f"({len(tops)} trials × {len(offsets)} offsets × {len(base_seeds)} base seeds)",
        flush=True,
    )

    odysseus_py = Path.home() / ".local/share/uv/tools/odysseus/bin/python3"
    if not odysseus_py.exists():
        print(f"[error] odysseus tool python missing: {odysseus_py}", file=sys.stderr)
        return 2
    t0 = time.time()
    rc = subprocess.run(
        [
            str(odysseus_py),
            "-m",
            "odysseus.dispatch",
            "--project",
            "exp-6-cortical-frequency-scaffolding",
            "--workers",
            args.workers,
            "--max-per-worker",
            str(args.max_per_worker),
            "--commands-file",
            str(cmd_file),
        ],
        check=False,
    ).returncode
    elapsed = time.time() - t0

    # Aggregate reeval fitnesses per trial.
    reeval_rows: List[Dict] = []
    for t in tops:
        trial_idx = int(t["trial"])
        fitnesses: List[float] = []
        for d in seed_out_dirs[trial_idx]:
            rp = d / "results.json"
            if rp.exists():
                with rp.open() as f:
                    fitnesses.append(float(json.load(f).get("eval_fitness", 0.0)))
        if fitnesses:
            mean = sum(fitnesses) / len(fitnesses)
        else:
            mean = 0.0
        gap = float(t["fitness"]) - mean
        reeval_rows.append(
            {
                "trial": trial_idx,
                "phase2_fitness": float(t["fitness"]),
                "reeval_fitnesses": fitnesses,
                "reeval_mean": mean,
                "gap": gap,
                "params": t["params"],
            }
        )
    reeval_rows.sort(key=lambda r: -r["reeval_mean"])
    for rank, r in enumerate(reeval_rows, 1):
        r["rank_post"] = rank
    (campaign_dir / "reeval.json").write_text(json.dumps(reeval_rows, indent=2))
    print(
        f"[phase3] done rc={rc} elapsed={elapsed:.1f}s → {campaign_dir / 'reeval.json'}",
        flush=True,
    )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
