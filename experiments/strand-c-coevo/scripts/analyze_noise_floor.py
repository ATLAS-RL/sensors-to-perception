"""L2.1 — analyse noise-floor results.

Reads:
    tmp/noise-floor/noise_floor_extrinsic_only/seed_<NNNN>/results.json
    tmp/noise-floor/noise_floor_top1_bo_s2026/seed_<NNNN>/results.json

Reports:
    - per-config mean, std over 10 fresh seeds
    - gap = mean(extrinsic) - mean(BO)
    - gap / eval_std ratio
    - observed Phase-2 gap for comparison (mean(extrinsic best_fitness) - mean(BO post-reeval))

Writes:
    tmp/noise-floor-analysis/noise_floor.{json,md}

Usage:
    uv run python scripts/analyze_noise_floor.py \
        --floor-dir tmp/noise-floor \
        --phase1-dir tmp/phase1 \
        --out tmp/noise-floor-analysis
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

CONFIGS = {
    "extrinsic_only": "noise_floor_extrinsic_only",
    "top1_bo_s2026": "noise_floor_top1_bo_s2026",
}


def load_fitnesses(floor_dir: Path, label: str) -> List[float]:
    vals: List[float] = []
    for r in sorted((floor_dir / label).glob("seed_*/results.json")):
        vals.append(float(json.loads(r.read_text())["best_fitness"]))
    return vals


def load_phase2_gap(phase1_dir: Path) -> Dict[str, float]:
    ex_vals: List[float] = []
    bo_vals: List[float] = []
    for seed_dir in sorted((phase1_dir / "extrinsic_only").glob("seed_*")):
        ex_vals.append(float(json.loads((seed_dir / "results.json").read_text())["best_fitness"]))
    for seed_dir in sorted((phase1_dir / "bayesian_opt").glob("seed_*")):
        for off in (10000, 20000):
            p = seed_dir / f"reevaluation_off{off}.json"
            if p.exists():
                bo_vals.append(float(json.loads(p.read_text())["reeval_fitness"]))
    return {
        "n_extrinsic": len(ex_vals),
        "n_bo_post_reeval": len(bo_vals),
        "mean_extrinsic": float(np.mean(ex_vals)) if ex_vals else float("nan"),
        "mean_bo_post_reeval": float(np.mean(bo_vals)) if bo_vals else float("nan"),
        "gap": float(np.mean(ex_vals) - np.mean(bo_vals)) if ex_vals and bo_vals else float("nan"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--floor-dir", type=Path, default=Path("tmp/noise-floor"))
    parser.add_argument("--phase1-dir", type=Path, default=Path("tmp/phase1"))
    parser.add_argument("--out", type=Path, default=Path("tmp/noise-floor-analysis"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    per_cfg: Dict[str, dict] = {}
    for short, label in CONFIGS.items():
        vals = load_fitnesses(args.floor_dir, label)
        if not vals:
            per_cfg[short] = {"n": 0, "note": "no results yet"}
            continue
        per_cfg[short] = {
            "label": label,
            "n": len(vals),
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
            "fitnesses": vals,
        }

    phase2 = load_phase2_gap(args.phase1_dir)

    # The floor diagnostic.
    ex_std = per_cfg.get("extrinsic_only", {}).get("std")
    bo_std = per_cfg.get("top1_bo_s2026", {}).get("std")
    phase2_gap = phase2["gap"]
    # Pooled std approximates a single "eval noise floor" for the fitness scale.
    ex_n = per_cfg.get("extrinsic_only", {}).get("n", 0)
    bo_n = per_cfg.get("top1_bo_s2026", {}).get("n", 0)
    if ex_std is not None and bo_std is not None and ex_n > 1 and bo_n > 1:
        pooled_var = ((ex_n - 1) * ex_std**2 + (bo_n - 1) * bo_std**2) / (ex_n + bo_n - 2)
        pooled_std = float(np.sqrt(pooled_var))
    else:
        pooled_std = float("nan")

    summary = {
        "per_config": per_cfg,
        "phase2_reference": phase2,
        "pooled_eval_std": pooled_std,
        "phase2_gap_over_eval_std": (
            phase2_gap / pooled_std
            if pooled_std and not np.isnan(pooled_std) and pooled_std > 0
            else float("nan")
        ),
    }
    (args.out / "noise_floor.json").write_text(json.dumps(summary, indent=2))

    # Verdict
    ratio = summary["phase2_gap_over_eval_std"]
    if isinstance(ratio, float) and not np.isnan(ratio):
        if ratio < 1.0:
            verdict = (
                "**Phase-2 extrinsic-vs-BO gap is below 1× the eval-noise floor. "
                "Honest framing: the two are statistically indistinguishable on this fitness scale.**"
            )
        elif ratio < 2.0:
            verdict = (
                "**Phase-2 gap is between 1× and 2× the eval-noise floor — claim must be hedged.**"
            )
        else:
            verdict = f"**Phase-2 gap is {ratio:.1f}× the eval-noise floor — the advantage is defensibly above noise.**"
    else:
        verdict = "Insufficient data — rerun after tasks complete."

    md = [
        "# Noise-floor diagnostic",
        "",
        "## Per-config (same `x`, 10 fresh seeds)",
        "",
        "| Config | n | mean | std | min | max |",
        "|--------|--:|-----:|----:|----:|----:|",
    ]
    for short, data in per_cfg.items():
        if data.get("n", 0):
            md.append(
                f"| {short} | {data['n']} | {data['mean']:.4f} | {data['std']:.4f} | "
                f"{data['min']:.4f} | {data['max']:.4f} |"
            )
        else:
            md.append(f"| {short} | 0 | — | — | — | — |")
    md += [
        "",
        f"**Pooled eval-noise std** (over the two configs, 20 evals at fresh seeds): `{pooled_std:.4f}`",
        "",
        "## Phase-2 reference",
        "",
        f"- mean(extrinsic Phase-1 fitness, n={phase2['n_extrinsic']}) = {phase2['mean_extrinsic']:.4f}",
        f"- mean(BO post-reeval, n={phase2['n_bo_post_reeval']}) = {phase2['mean_bo_post_reeval']:.4f}",
        f"- Phase-2 gap = {phase2['gap']:+.4f}",
        "",
        "## Diagnostic",
        "",
        (
            f"- Phase-2 gap / pooled_eval_std = {ratio:.2f}"
            if isinstance(ratio, float) and not np.isnan(ratio)
            else "- ratio unavailable"
        ),
        "",
        verdict,
    ]
    (args.out / "noise_floor.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
