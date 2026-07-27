#!/usr/bin/env python3
"""Generate a canonical campaign directory + tasks.txt for dispatch.py.

Usage:

    uv run python scripts/prepare_campaign.py \\
        --phase phase0 --description smoke \\
        --conditions pixel_baseline,cfs_input,cfs_net,cfs_coupled \\
        --seeds 42,123 --timesteps 5000 \\
        [--worker-project-dir /mnt/mac/workspace/atlas-rl/exp-6-cortical-frequency-scaffolding]

Writes:
    runs/<YYYY-MM-DD_HH-MM>_NNN-<phase>-<desc>/
        run.md            (template through Command section)
        config.yaml       (resolved campaign config)
        env.lock          (copy of uv.lock if available)
        diff.patch        (git diff HEAD, if in git)
        tasks.txt         (one dispatch command per line)
"""

from __future__ import annotations

import argparse
import datetime as _dt
import shutil
import subprocess
from pathlib import Path
from textwrap import dedent

from exp6.utils.seeds import seed_list

REPO_ROOT = Path(__file__).resolve().parents[1]


def _next_run_dir(phase: str, description: str) -> Path:
    stamp = _dt.datetime.now().strftime("%Y-%m-%d_%H-%M")
    runs = REPO_ROOT / "runs"
    runs.mkdir(exist_ok=True)
    # Index NNN: next free 3-digit prefix for this date
    existing = [d.name for d in runs.iterdir() if d.is_dir()]
    nnn = 1
    while any(f"{stamp}_{nnn:03d}-" in n for n in existing):
        nnn += 1
    safe_desc = description.lower().replace(" ", "-")
    out = runs / f"{stamp}_{nnn:03d}-{phase}-{safe_desc}"
    out.mkdir()
    (out / "seeds").mkdir()
    return out


def _write_file(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def _capture_diff() -> str:
    try:
        out = subprocess.check_output(
            ["git", "diff", "HEAD"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL, text=True
        )
        return out
    except Exception:
        return ""


def _build_command_line(
    worker_project_dir: str,
    condition: str,
    seed: int,
    output_dir: str,
    total_timesteps: int,
    device: str,
    wandb_enabled: bool,
    extra_overrides: str,
) -> str:
    """Produce the tasks.txt line for a single (condition, seed).

    The SSH wrapper `cd`s into /home/ivantha/projects/<project>/ on the worker
    before executing. scripts/ is a symlink to the Mac-side SMB tree; .venv/ is
    Linux-local. So we DO NOT prepend `cd /mnt/mac/...` — that would break the
    relative `.venv/bin/python` lookup. `worker_project_dir` is only used for
    the output path, which must point at the SMB tree so results are visible
    from the Mac.
    """
    cmd = (
        ".venv/bin/python scripts/run_one.py "
        f"--condition {condition} --seed {seed} "
        f'--output-dir "{output_dir}" '
        f"--total-timesteps {total_timesteps} "
        f"--device {device}"
    )
    if wandb_enabled:
        cmd += " --wandb"
    if extra_overrides:
        cmd += f' --schedule-overrides "{extra_overrides}"'
    return cmd


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True)
    ap.add_argument("--description", default="")
    ap.add_argument("--conditions", required=True, help="comma-separated")
    ap.add_argument("--seeds", default="", help="comma-separated or omit for default")
    ap.add_argument(
        "--num-seeds", type=int, default=0, help="if nonzero, take first N from canonical list"
    )
    ap.add_argument("--timesteps", type=int, default=25000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--wandb", action="store_true", default=True)
    ap.add_argument(
        "--worker-project-dir",
        default="/mnt/mac/workspace/atlas-rl/exp-6-cortical-frequency-scaffolding",
    )
    ap.add_argument(
        "--schedule-overrides",
        default="",
        help="applied to all tasks",
    )
    args = ap.parse_args()

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    if args.seeds:
        seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    else:
        n = args.num_seeds or 2
        seeds = seed_list(n)

    run_dir = _next_run_dir(args.phase, args.description or args.phase)
    (run_dir / "seeds").mkdir(exist_ok=True)

    # tasks.txt
    tasks_path = run_dir / "tasks.txt"
    lines: list = []
    for condition in conditions:
        for seed in seeds:
            seed_out = (
                f"{args.worker_project_dir}/runs/{run_dir.name}/seeds/"
                f"{condition}_seed_{int(seed):04d}"
            )
            cmd = _build_command_line(
                worker_project_dir=args.worker_project_dir,
                condition=condition,
                seed=seed,
                output_dir=seed_out,
                total_timesteps=args.timesteps,
                device=args.device,
                wandb_enabled=args.wandb,
                extra_overrides=args.schedule_overrides,
            )
            lines.append(cmd)
    tasks_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # env.lock snapshot
    lock_src = REPO_ROOT / "uv.lock"
    if lock_src.exists():
        shutil.copy2(lock_src, run_dir / "env.lock")

    # diff.patch
    diff_path = run_dir / "diff.patch"
    diff = _capture_diff()
    _write_file(diff_path, diff)

    # config.yaml (resolved campaign config)
    config_yaml = dedent(f"""\
        campaign: {run_dir.name}
        phase: {args.phase}
        description: {args.description}
        conditions: {conditions}
        seeds: {seeds}
        timesteps: {args.timesteps}
        device: {args.device}
        wandb: {args.wandb}
        worker_project_dir: {args.worker_project_dir}
        schedule_overrides: {args.schedule_overrides!r}
        """)
    _write_file(run_dir / "config.yaml", config_yaml)

    # run.md template
    total = len(lines)
    run_md = dedent(f"""\
        # {args.phase}: {args.description}

        | Field | Value |
        |---|---|
        | Date | {_dt.datetime.now().strftime("%Y-%m-%d")} |
        | Project | exp-6-cortical-frequency-scaffolding |
        | Status | submitted |
        | Worker | ivantha-worker-0 |
        | Device | {args.device} |
        | Conditions | {conditions} |
        | Seeds (n) | {seeds} ({len(seeds)}) |
        | Timesteps | {args.timesteps} |
        | Total runs | {total} |

        ## Why
        TODO.

        ## What Changed
        See `diff.patch`.

        ## Command
        ```bash
        odysseus dispatch \\
            --project exp-6-cortical-frequency-scaffolding \\
            --workers ivantha-worker-0 --max-per-worker 2 \\
            --commands-file runs/{run_dir.name}/tasks.txt
        ```

        Raw per-seed results: `runs/{run_dir.name}/seeds/<condition>_seed_<NNNN>/results.json`

        ## Results
        TODO.

        **Gate:** TODO — GO / STOP / PIVOT.

        ## Next
        TODO.
        """)
    _write_file(run_dir / "run.md", run_md)

    print(run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
