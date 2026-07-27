"""Phase 3 factorial slice on top-k Phase 1 configs.

For each of the top-k configs found in Phase 1:

  - Reward fixed, sensory substituted with 4 regimes: full_perception,
    fixed_mild, fixed_heavy, and the top config's own sensory schedule
    (included as self-control).
  - Sensory fixed, reward substituted with 3 regimes: extrinsic_only (zeros),
    uniform (0.5s), hand_tuned (exp-0 domain-expert values).

Each factorial cell is run at N_SEEDS seeds via run_fixed_x.py.

Usage:
    uv run python scripts/run_phase3_factorial.py \
        --phase1-dir tmp/phase1 \
        --top-k 5 \
        --seeds 42,123,456,789,1337 \
        --output-dir tmp/phase3-factorial \
        --max-concurrent 2 \
        --wandb

This generates the factorial x-specs (JSON files) under <output-dir>/specs/ and
then calls run_fixed_x.py for every (spec, seed) cell.

Analysis: see scripts/analyze_phase3.py — consumes the results.json files +
exp5/analysis/interaction_analysis for 2-way ANOVA.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product
from pathlib import Path
from typing import List, Tuple

import numpy as np


def _load_phase1_top_k(phase1_dir: Path, k: int) -> List[dict]:
    rows = []
    # Include only search methods (drop fixed baselines which would be identical).
    for p in sorted(phase1_dir.glob("*/seed_*/results.json")):
        method = p.parent.parent.name
        if method in ("extrinsic_only", "uniform", "hand_tuned"):
            continue
        d = json.loads(p.read_text())
        rows.append(d)
    rows.sort(key=lambda r: -float(r["best_fitness"]))
    return rows[:k]


def _build_specs(top_configs: List[dict], output_dir: Path) -> List[Path]:
    """Generate the factorial x-spec JSON files. Returns list of spec paths."""
    from exp5.baselines._fixed_points import extrinsic_only_joint_x, hand_tuned_joint_x
    from exp5.design_spaces.joint import JointDesignSpace
    from exp5.sensory.conditions import (
        fixed_heavy,
        fixed_mild,
        full_perception,
    )

    js = JointDesignSpace()
    uniform_x = np.full(18, 0.5)
    extrinsic_x = extrinsic_only_joint_x(js)
    handtuned_x = hand_tuned_joint_x(js)

    spec_dir = output_dir / "specs"
    spec_dir.mkdir(parents=True, exist_ok=True)

    specs: List[Path] = []
    for i, r in enumerate(top_configs, 1):
        base_x = np.asarray(r["best_x"], dtype=float)
        base_reward = base_x[:5]
        base_sensory = base_x[5:]
        method = r["method"]
        seed_src = int(r["seed"])

        # --- Sensor variants (reward fixed = top config reward)
        sensor_regimes = {
            "full_perception": js.sensory_space.encode(full_perception()[0]),
            "fixed_mild": js.sensory_space.encode(fixed_mild()[0]),
            "fixed_heavy": js.sensory_space.encode(fixed_heavy()[0]),
            "self": base_sensory,  # control: same schedule the top config had
        }
        for name, s_x in sensor_regimes.items():
            label = f"top{i}_{method}_s{seed_src}__sensor_{name}"
            x = np.concatenate([base_reward, np.asarray(s_x, dtype=float)])
            spec_path = spec_dir / f"{label}.json"
            spec_path.write_text(
                json.dumps(
                    {
                        "label": label,
                        "best_x": x.tolist(),
                        "source_config_idx": i,
                        "source_method": method,
                        "source_seed": seed_src,
                        "variant_axis": "sensor",
                        "variant_name": name,
                    },
                    indent=2,
                )
            )
            specs.append(spec_path)

        # --- Reward variants (sensory fixed = top config sensory)
        reward_regimes = {
            "extrinsic_only": extrinsic_x[:5],
            "uniform": uniform_x[:5],
            "hand_tuned": handtuned_x[:5],
            "self": base_reward,
        }
        for name, r_x in reward_regimes.items():
            label = f"top{i}_{method}_s{seed_src}__reward_{name}"
            x = np.concatenate([np.asarray(r_x, dtype=float), base_sensory])
            spec_path = spec_dir / f"{label}.json"
            spec_path.write_text(
                json.dumps(
                    {
                        "label": label,
                        "best_x": x.tolist(),
                        "source_config_idx": i,
                        "source_method": method,
                        "source_seed": seed_src,
                        "variant_axis": "reward",
                        "variant_name": name,
                    },
                    indent=2,
                )
            )
            specs.append(spec_path)

    return specs


def _run_one(spec: Path, seed: int, args) -> Tuple[str, int, str]:
    label = spec.stem
    out_file = Path(args.output_dir) / label / f"seed_{seed:04d}" / "results.json"
    if out_file.exists() and not args.force:
        return (f"{label}/seed_{seed:04d}", 0, "[skip] exists")
    cmd = [
        "uv",
        "run",
        "python",
        "scripts/run_fixed_x.py",
        "--x-json",
        str(spec),
        "--seed",
        str(seed),
        "--training-episodes",
        str(args.training_episodes),
        "--eval-episodes",
        str(args.eval_episodes),
        "--max-steps",
        str(args.max_steps),
        "--device",
        args.device,
        "--output-dir",
        str(args.output_dir),
    ]
    if args.wandb:
        cmd.extend(["--wandb", "--wandb-project", args.wandb_project])
        if args.wandb_tags:
            cmd.extend(["--wandb-tags", args.wandb_tags])
    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=os.environ.copy())
    wall = time.monotonic() - t0
    tail = (proc.stdout.splitlines() + proc.stderr.splitlines())[-2:]
    return (f"{label}/seed_{seed:04d}", proc.returncode, f"wall={wall:.0f}s  " + " | ".join(tail))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase1-dir", type=Path, default=Path("tmp/phase1"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--seeds", default="42,123,456,789,1337")
    parser.add_argument("--output-dir", type=Path, default=Path("tmp/phase3-factorial"))
    parser.add_argument("--training-episodes", type=int, default=100)
    parser.add_argument("--eval-episodes", type=int, default=80)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--device", default=os.environ.get("DEVICE", "cuda"))
    parser.add_argument("--max-concurrent", type=int, default=2)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", default="exp-5-reward-sensory-coevolution")
    parser.add_argument("--wandb-tags", default="phase3,factorial")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--dry-run", action="store_true", help="Only generate specs, do not dispatch."
    )
    args = parser.parse_args()

    top_configs = _load_phase1_top_k(args.phase1_dir, args.top_k)
    if not top_configs:
        print(f"No Phase 1 search results under {args.phase1_dir}", file=sys.stderr)
        return 1
    print(
        f"Loaded top-{len(top_configs)} from Phase 1: "
        f"{[(c['method'], c['seed'], round(c['best_fitness'], 4)) for c in top_configs]}"
    )

    specs = _build_specs(top_configs, args.output_dir)
    print(f"Generated {len(specs)} factorial x-specs under {args.output_dir}/specs/")

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    pairs = list(product(specs, seeds))
    print(f"Factorial cells: {len(pairs)} ({len(specs)} specs × {len(seeds)} seeds)")

    if args.dry_run:
        print("--dry-run requested; not dispatching.")
        return 0

    rc_total = 0
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.max_concurrent) as ex:
        futures = {ex.submit(_run_one, spec, seed, args): (spec, seed) for spec, seed in pairs}
        done = 0
        for fut in as_completed(futures):
            label, rc, tail = fut.result()
            done += 1
            print(f"[{done:3d}/{len(pairs)}] {label}  rc={rc}  {tail}", flush=True)
            if rc != 0:
                rc_total = rc

    print(f"phase3 factorial done in {time.monotonic() - t0:.0f}s; rc_total={rc_total}")
    return rc_total


if __name__ == "__main__":
    sys.exit(main())
