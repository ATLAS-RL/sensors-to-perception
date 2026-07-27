#!/usr/bin/env python3
"""Post-run analysis for PLAN3 A1.

Reads every `seeds/*/results.json` under the campaign, aggregates per-condition
eval success and reward, computes Cohen's d vs pixel_baseline, and emits a
markdown table that can be pasted into the campaign's `run.md` Results section.

Usage:
    uv run python scripts/analyze_plan3_a1.py
    uv run python scripts/analyze_plan3_a1.py --campaign runs/2026-04-14_00-50_plan3-a1-aux-prediction
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = PROJECT_ROOT / "runs"


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Pooled-SD Cohen's d. Returns 0 if both arrays are constant."""
    if len(a) < 2 or len(b) < 2:
        return 0.0
    va, vb = a.var(ddof=1), b.var(ddof=1)
    pooled_sd = np.sqrt((va + vb) / 2)
    if pooled_sd == 0:
        return 0.0
    return float((a.mean() - b.mean()) / pooled_sd)


def load_condition_results(campaign: Path) -> dict[str, dict[int, dict]]:
    """Map condition -> seed -> result dict."""
    by_cond: dict[str, dict[int, dict]] = {}
    for seed_dir in (campaign / "seeds").iterdir():
        if not seed_dir.is_dir():
            continue
        r_path = seed_dir / "results.json"
        if not r_path.exists():
            continue

        # Directory is named <condition>_seed_<NNNN>
        name = seed_dir.name
        if "_seed_" not in name:
            continue
        cond, _, seed_s = name.rpartition("_seed_")
        try:
            seed = int(seed_s)
        except ValueError:
            continue

        with open(r_path) as f:
            by_cond.setdefault(cond, {})[seed] = json.load(f)
    return by_cond


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--campaign",
        type=str,
        default=None,
        help="Campaign directory (default: latest plan3-a1-* campaign)",
    )
    args = parser.parse_args()

    if args.campaign:
        campaign = Path(args.campaign)
        if not campaign.is_absolute():
            campaign = PROJECT_ROOT / campaign
    else:
        candidates = sorted(RUNS_DIR.glob("*_plan3-a1-*"))
        if not candidates:
            print("No plan3-a1-* campaign found in runs/")
            return 1
        campaign = candidates[-1]

    print(f"Campaign: {campaign.name}")
    by_cond = load_condition_results(campaign)

    if not by_cond:
        print("No per-seed results.json files yet.")
        return 1

    # pixel_baseline is the reference
    baseline_name = "pixel_baseline"
    baseline = by_cond.get(baseline_name, {})
    baseline_sr = np.array([r.get("eval_success_rate", float("nan")) for r in baseline.values()])

    print("\nSeeds per condition:")
    for cond in sorted(by_cond):
        print(f"  {cond:20s}  n={len(by_cond[cond])}  seeds={sorted(by_cond[cond])}")

    # Print table
    print("\n| Condition | n | Mean Eval SR | Std | Diff vs pixel | Cohen's d |")
    print("|-----------|---|--------------|-----|---------------|-----------|")
    for cond in ["pixel_baseline", "aux_w0.1", "aux_w0.5", "aux_w1.0", "aux_w2.0"]:
        if cond not in by_cond:
            print(f"| {cond} | 0 | — | — | — | — |")
            continue
        seeds = sorted(by_cond[cond])
        srs = np.array([by_cond[cond][s]["eval_success_rate"] for s in seeds])
        mean_sr = srs.mean()
        std_sr = srs.std(ddof=1) if len(srs) > 1 else 0.0
        if cond == baseline_name:
            diff = 0.0
            d = 0.0
            diff_str = "—"
            d_str = "—"
        else:
            diff = mean_sr - baseline_sr.mean() if len(baseline_sr) else float("nan")
            d = cohens_d(srs, baseline_sr) if len(baseline_sr) >= 2 else 0.0
            diff_str = f"{diff*100:+.1f}pp"
            d_str = f"{d:+.3f}"
        print(
            f"| {cond} | {len(seeds)} | "
            f"{mean_sr*100:.1f}% | {std_sr*100:.1f}% | {diff_str} | {d_str} |"
        )

    # Gate decision
    print("\n### Gate")
    aux_diffs = {}
    for cond in ["aux_w0.1", "aux_w0.5", "aux_w1.0", "aux_w2.0"]:
        if cond not in by_cond or not baseline_sr.size:
            continue
        srs = np.array([r["eval_success_rate"] for r in by_cond[cond].values()])
        aux_diffs[cond] = srs.mean() - baseline_sr.mean()

    if not aux_diffs:
        print("No aux conditions to evaluate.")
        return 0

    best = max(aux_diffs, key=aux_diffs.get)
    best_diff_pp = aux_diffs[best] * 100
    if best_diff_pp >= 5.0:
        verdict = f"**GO**: {best} beats pixel_baseline by {best_diff_pp:+.1f}pp (>= 5pp threshold). Proceed to A2."
    elif best_diff_pp >= 2.0:
        verdict = f"**INVESTIGATE**: best condition {best} is {best_diff_pp:+.1f}pp (< 5pp threshold but trending positive). Consider more seeds."
    else:
        verdict = f"**STOP**: best condition {best} is only {best_diff_pp:+.1f}pp vs pixel. No aux_weight meets the 5pp gate. Pivot per PLAN3 fallback."
    print(verdict)

    return 0


if __name__ == "__main__":
    sys.exit(main())
