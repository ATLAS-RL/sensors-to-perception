"""Empirical k-offset SE decomposition on the small-sample catalogue cells.

Validates the analytical SE = sqrt(tau^2 / k + sigma^2 / (k*m)) argument from
section 2.2 by partitioning the 6 reeval seeds per top-1 candidate (3 at offset
+10000, 3 at offset +20000) into k = {1, 2, 3} groupings and computing the
realised SE under each.

Cells covered (where multi-seed-per-offset structure exists):
  - Fovea 4-D: exp-3 phase3-reeval, 5 candidates x 6 seeds = 30 reads
  - CFS net-mask 4-D: exp-6 first reeval-top5, 5 candidates x 6 seeds = 30
  - CFS input-band 4-D: exp-6 second reeval-top5, 5 candidates x 6 seeds = 30
  - Learned-mask beta 1-D: exp-4 phase3-reeval, 3 candidates x 6 seeds = 18

Within-offset variance (sigma^2) is pooled across (candidate, offset) cells.
Between-offset variance (tau^2 + sigma^2/3 by nested-ANOVA) is computed as the
variance of (offset_a_mean, offset_b_mean) across candidates. We report the
ratio between-offset / within-offset to check whether tau^2 ~ 0 holds.

Output: figures/exp6_wc_k_offset_se.csv with columns
    cell, n_candidates,
    sigma2_within, sigma2_between_offset, ratio,
    se_k1, se_k2, se_k3
"""

from __future__ import annotations

import os
import csv
import json
import sys
from pathlib import Path
from statistics import mean, pvariance

# ATLAS_ROOT is the workspace dir holding the experiment sub-projects; if unset,
# infer it as the grandparent of this repo (scripts/ -> repo -> workspace), so the
# script runs from a checkout without extra configuration (mirrors
# holm_bonferroni_grid.py).
_env_root = os.environ.get("ATLAS_ROOT", "")
ATLAS = Path(_env_root) if _env_root else Path(__file__).resolve().parents[2]
EXP3 = ATLAS / "exp-3-foveated-vision"
EXP4 = ATLAS / "exp-4-emergent-foveation"
EXP6 = ATLAS / "exp-6-cortical-frequency-scaffolding"

OUT = Path(__file__).resolve().parent.parent / "figures" / "exp6_wc_k_offset_se.csv"

FOVEA_REEVAL = EXP3 / "runs" / "2026-04-17_12-30_004-phase3-reeval" / "reeval_results.json"
CFS_NET_DIR = EXP6 / "runs" / "2026-04-19_01-30_001-phase3-reeval-top5"
CFS_INPUT_DIR = EXP6 / "runs" / "2026-04-19_04-38_001-phase3-reeval-top5"
LEARNED_MASK_DIR = EXP4 / "runs" / "2026-04-17_20-10_005-phase3-reeval" / "seeds"


def fovea_per_candidate() -> list[tuple[list[float], list[float]]]:
    """Return [(offset_a_seeds, offset_b_seeds)] per top-5 candidate."""
    out = []
    if not FOVEA_REEVAL.exists():
        return out
    for cand in json.loads(FOVEA_REEVAL.read_text()):
        a = list(map(float, cand["reeval_10k_seeds"]))
        b = list(map(float, cand["reeval_20k_seeds"]))
        if len(a) == 3 and len(b) == 3:
            out.append((a, b))
    return out


def cfs_per_candidate(run_dir: Path) -> list[tuple[list[float], list[float]]]:
    """Load per-trial seed JSONs, split by offset."""
    seeds_dir = run_dir / "seeds"
    by_trial: dict[str, dict[int, list[float]]] = {}
    if not seeds_dir.exists():
        return []
    for sd in sorted(seeds_dir.iterdir()):
        if not sd.is_dir():
            continue
        rj = sd / "results.json"
        if not rj.exists():
            continue
        d = json.loads(rj.read_text())
        seed = int(d["seed"])
        offset = (seed // 10000) * 10000
        trial_id = sd.name.split("_")[0]
        by_trial.setdefault(trial_id, {}).setdefault(offset, []).append(float(d["eval_fitness"]))
    out = []
    for trial_id in sorted(by_trial.keys()):
        offsets = by_trial[trial_id]
        a = sorted(offsets.get(10000, []))
        b = sorted(offsets.get(20000, []))
        if len(a) == 3 and len(b) == 3:
            out.append((a, b))
    return out


def learned_mask_per_candidate() -> list[tuple[list[float], list[float]]]:
    """exp-4: 3 beta levels (= candidates), each with 6 reeval seeds across two offsets.

    The learned-mask phase3-reeval result schema does not carry eval_fitness; we
    use eval_success_rate as the per-seed scalar (consistent with how Phase 2
    selected the top-1 candidate and matches the success_rate component of the
    paper's fitness weighting at fixed efficiency / reward).
    """
    by_beta: dict[str, dict[int, list[float]]] = {}
    if not LEARNED_MASK_DIR.exists():
        return []
    for sd in sorted(LEARNED_MASK_DIR.iterdir()):
        if not sd.is_dir():
            continue
        rj = sd / "results.json"
        if not rj.exists():
            continue
        d = json.loads(rj.read_text())
        # The exp-4 reeval JSONs encode the offset in `condition` (e.g.
        # "learned_b0_off10000"); strip the "_off<offset>" suffix so each beta
        # level surfaces as one candidate with two offset groupings.
        cond = d.get("condition", sd.name).split("_off")[0]
        seed = int(d["seed"])
        offset = (seed // 10000) * 10000
        by_beta.setdefault(cond, {}).setdefault(offset, []).append(float(d["eval_success_rate"]))
    out = []
    for cond in sorted(by_beta.keys()):
        offsets = by_beta[cond]
        a = sorted(offsets.get(10000, []))
        b = sorted(offsets.get(20000, []))
        if len(a) == 3 and len(b) == 3:
            out.append((a, b))
    return out


def realised_se(per_cand: list[tuple[list[float], list[float]]]) -> dict:
    """Compute aggregated within/between variances and per-k realised SE.

    Per-k realised SE: across candidates, compute the per-candidate SE of the
    mean under the k-partitioning, then average. Reported as the typical SE a
    practitioner sees for one candidate's reeval mean at fixed total = 6.
    """
    if not per_cand:
        return {}

    within_vars: list[float] = []
    between_vars: list[float] = []
    se_k1_per_cand: list[float] = []
    se_k2_per_cand: list[float] = []
    se_k3_per_cand: list[float] = []

    for a, b in per_cand:
        within_vars.append(pvariance(a))
        within_vars.append(pvariance(b))
        offset_means = [mean(a), mean(b)]
        between_vars.append(pvariance(offset_means))

        all6 = a + b
        # k = 1: pool all 6 as one offset.
        se_k1_per_cand.append((pvariance(all6) / 6) ** 0.5)
        # k = 2: actual offset structure, mean of (mean_a, mean_b).
        se_k2_per_cand.append((pvariance(offset_means) / 2) ** 0.5)
        # k = 3: synthetic 3 pairs of 2. Use sequential pairs from the
        # interleaved (a, b) list to avoid offset-bias in the synthetic split.
        interleaved = [a[0], b[0], a[1], b[1], a[2], b[2]]
        pairs = [interleaved[0:2], interleaved[2:4], interleaved[4:6]]
        pair_means = [mean(p) for p in pairs]
        se_k3_per_cand.append((pvariance(pair_means) / 3) ** 0.5)

    sigma2_within = mean(within_vars)
    sigma2_between = mean(between_vars)
    ratio = sigma2_between / sigma2_within if sigma2_within > 0 else float("nan")

    return {
        "sigma2_within": sigma2_within,
        "sigma2_between_offset": sigma2_between,
        "ratio": ratio,
        "se_k1": mean(se_k1_per_cand),
        "se_k2": mean(se_k2_per_cand),
        "se_k3": mean(se_k3_per_cand),
        "n_candidates": len(per_cand),
    }


def main() -> int:
    cells = [
        ("fovea_4d", fovea_per_candidate()),
        ("cfs_net_4d", cfs_per_candidate(CFS_NET_DIR)),
        ("cfs_input_4d", cfs_per_candidate(CFS_INPUT_DIR)),
        ("learned_mask_1d", learned_mask_per_candidate()),
    ]

    rows: list[dict] = []
    for label, per_cand in cells:
        stats = realised_se(per_cand)
        if not stats:
            print(f"[skip] {label}: no per-candidate data found")
            continue
        rows.append({
            "cell": label,
            "n_candidates": stats["n_candidates"],
            "sigma2_within": f"{stats['sigma2_within']:.6f}",
            "sigma2_between_offset": f"{stats['sigma2_between_offset']:.6f}",
            "ratio": f"{stats['ratio']:.3f}",
            "se_k1": f"{stats['se_k1']:.4f}",
            "se_k2": f"{stats['se_k2']:.4f}",
            "se_k3": f"{stats['se_k3']:.4f}",
        })
        print(f"[ok] {label:18s} n={stats['n_candidates']:2d} "
              f"sigma^2_w={stats['sigma2_within']:.4f} "
              f"sigma^2_b={stats['sigma2_between_offset']:.4f} "
              f"ratio={stats['ratio']:.2f}  "
              f"SE k=1:{stats['se_k1']:.3f} k=2:{stats['se_k2']:.3f} k=3:{stats['se_k3']:.3f}")

    if not rows:
        print(
            f"[fatal] no per-candidate reeval data found under {ATLAS} "
            f"(exp-3 / exp-4 / exp-6). Set ATLAS_ROOT to a workspace clone with the "
            f"phase3-reeval runs. Refusing to overwrite the committed {OUT.name} "
            f"with empty output.",
            file=sys.stderr,
        )
        return 1

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "cell", "n_candidates",
            "sigma2_within", "sigma2_between_offset", "ratio",
            "se_k1", "se_k2", "se_k3",
        ])
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {len(rows)} rows to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
