"""Cross-offset Pearson r diagnostic for paired-offset reevaluation.

Two cell families are reported separately because they measure different
quantities under the same name:

  Within-candidate r: paired reads of the same candidate at offsets
    +10k and +20k, matched by base seed. The cleanest test of "does pairing
    across offsets reduce the SE of F_reeval at fixed budget?". Sources:
        * fovea (n=15 pairs)
        * CFS network-mask (n=15)
        * CFS input-band (n=15)
        * learned-mask β (n=9)
    Pooled across all four small cells via Fisher-z weighting.

  Cross-candidate r: for the n=10-per-cell Phase 1 / Phase 2 cells
    each search seed produces a different selected candidate, with one
    reeval at each offset. Pearson r over those 10 (reeval_a, reeval_b)
    pairs reflects offset-agreement on the candidate ranking, not strict
    within-candidate independence. Reported per-method as a secondary
    diagnostic; pooled across the 14 (phase × method) cells via Fisher-z.

Output: figures/exp6_wc_cross_offset_r.csv with columns
    cell, kind, n_pairs, r_obs, fisher_z_lo, fisher_z_hi

A trailing summary row "POOLED_within_candidate" is the load-bearing
number used in §2.2 of the paper.
"""

from __future__ import annotations

import os
import csv
import json
import math
import re
import sys
from pathlib import Path

# ATLAS_ROOT is the workspace dir holding the experiment sub-projects; if unset,
# infer it as the grandparent of this repo (scripts/ -> repo -> workspace), so the
# script runs from a checkout without extra configuration (mirrors
# holm_bonferroni_grid.py).
_env_root = os.environ.get("ATLAS_ROOT", "")
ATLAS = Path(_env_root) if _env_root else Path(__file__).resolve().parents[2]
EXP1 = ATLAS / "exp-1-cross-space-optimizer-comparison"
EXP3 = ATLAS / "exp-3-foveated-vision"
EXP4 = ATLAS / "exp-4-emergent-foveation"
EXP6 = ATLAS / "exp-6-cortical-frequency-scaffolding"

OUT = Path(__file__).resolve().parent.parent / "figures" / "exp6_wc_cross_offset_r.csv"

METHODS_ORDER = ["ga", "random_search", "bayesian_opt", "cma_es",
                 "extrinsic_only", "uniform", "hand_tuned"]
PHASE1_METHODS = list(METHODS_ORDER) + ["hyperband_tpe", "bohb"]
PHASES = {
    "phase1_reward_5d": (EXP1 / "tmp" / "phase1-full", PHASE1_METHODS),
    "phase2_sensory_13d": (EXP1 / "tmp" / "phase2", list(METHODS_ORDER)),
}


def pearson_r(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0 or dy == 0:
        return 0.0
    return num / (dx * dy)


def fisher_z_ci(r: float, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n < 4 or abs(r) >= 1.0:
        return (float("nan"), float("nan"))
    z = math.atanh(r)
    se = 1.0 / math.sqrt(n - 3)
    crit = 1.959963984540054  # z_{0.975}
    z_lo, z_hi = z - crit * se, z + crit * se
    return (math.tanh(z_lo), math.tanh(z_hi))


def fisher_z_pool(rs: list[float], ns: list[int],
                  alpha: float = 0.05) -> tuple[float, float, float]:
    """Pool Pearson r values via Fisher-z with weights w_i = n_i - 3."""
    zs = [math.atanh(r) for r in rs]
    ws = [n - 3 for n in ns]
    z_pool = sum(w * z for w, z in zip(ws, zs)) / sum(ws)
    se_pool = 1.0 / math.sqrt(sum(ws))
    crit = 1.959963984540054
    z_lo, z_hi = z_pool - crit * se_pool, z_pool + crit * se_pool
    return (math.tanh(z_pool), math.tanh(z_lo), math.tanh(z_hi))


def fovea_pairs() -> list[tuple[float, float]]:
    """5 candidates × 3 base seeds matched within candidate."""
    p = EXP3 / "runs" / "2026-04-17_12-30_004-phase3-reeval" / "reeval_results.json"
    if not p.exists():
        return []
    data = json.loads(p.read_text())
    pairs: list[tuple[float, float]] = []
    for cand in data:
        a_seeds = cand["reeval_10k_seeds"]
        b_seeds = cand["reeval_20k_seeds"]
        for a, b in zip(a_seeds, b_seeds):
            pairs.append((float(a), float(b)))
    return pairs


def cfs_pairs(run_dir: Path) -> list[tuple[float, float]]:
    """Per-trial × per-base-seed pairs from the seeds/ subdirectory.
    Directory naming: trialNNNN_seed{1,2}NNNNN. The leading `1` or `2` of
    the 5-digit reeval seed encodes the offset (10000 / 20000 + base).
    """
    seeds_root = run_dir / "seeds"
    if not seeds_root.exists():
        return []
    by_trial: dict[int, dict[int, dict[str, float]]] = {}
    for sd in sorted(seeds_root.glob("trial*_seed*")):
        m = re.match(r"trial(\d{4})_seed(\d{6})", sd.name)
        if not m:
            continue
        trial = int(m.group(1))
        reeval_seed = int(m.group(2))
        offset = "a" if reeval_seed < 20000 else "b"
        base = reeval_seed - 10000 if offset == "a" else reeval_seed - 20000
        rj = sd / "results.json"
        if not rj.exists():
            continue
        d = json.loads(rj.read_text())
        # CFS results store fitness at top level under various keys; use
        # eval_success_rate as the canonical fitness field where possible,
        # falling back to fitness/success_rate.
        for key in ("eval_success_rate", "success_rate", "fitness", "best_fitness"):
            if key in d and d[key] is not None:
                fit = float(d[key])
                break
        else:
            continue
        by_trial.setdefault(trial, {}).setdefault(base, {})[offset] = fit
    pairs: list[tuple[float, float]] = []
    for trial, bases in by_trial.items():
        for base, offs in bases.items():
            if "a" in offs and "b" in offs:
                pairs.append((offs["a"], offs["b"]))
    return pairs


def learned_mask_pairs() -> list[tuple[float, float]]:
    """3 β-values × 3 base seeds matched within candidate.
    Directory: learned_b{β}_off{offset}_seed_{reeval_seed}/results.json.
    """
    seeds_root = EXP4 / "runs" / "2026-04-17_20-10_005-phase3-reeval" / "seeds"
    if not seeds_root.exists():
        return []
    by_cand: dict[str, dict[int, dict[str, float]]] = {}
    for sd in sorted(seeds_root.glob("learned_*_off*_seed_*")):
        m = re.match(r"(learned_b[^_]+)_off(\d+)_seed_(\d+)", sd.name)
        if not m:
            continue
        cand = m.group(1)
        offset_int = int(m.group(2))
        offset = "a" if offset_int == 10000 else "b"
        reeval_seed = int(m.group(3))
        base = reeval_seed - offset_int
        rj = sd / "results.json"
        if not rj.exists():
            continue
        d = json.loads(rj.read_text())
        for key in ("eval_success_rate", "success_rate", "fitness", "best_fitness"):
            if key in d and d[key] is not None:
                fit = float(d[key])
                break
        else:
            continue
        by_cand.setdefault(cand, {}).setdefault(base, {})[offset] = fit
    pairs: list[tuple[float, float]] = []
    for cand, bases in by_cand.items():
        for base, offs in bases.items():
            if "a" in offs and "b" in offs:
                pairs.append((offs["a"], offs["b"]))
    return pairs


def phase_method_pairs(method_dir: Path) -> list[tuple[float, float]]:
    """Phase 1 / Phase 2 cross-candidate pairs: one (reeval_a, reeval_b)
    per search seed (each seed's selected candidate)."""
    pairs: list[tuple[float, float]] = []
    for sd in sorted(method_dir.glob("seed_*")):
        a = sd / "reevaluation.json"
        b = sd / "reevaluation_b.json"
        if not (a.exists() and b.exists()):
            continue
        da = json.loads(a.read_text())
        db = json.loads(b.read_text())
        pairs.append((float(da["reeval_fitness"]), float(db["reeval_fitness"])))
    return pairs


def emit_row(rows, cell, kind, pairs):
    if len(pairs) < 4:
        rows.append({"cell": cell, "kind": kind, "n_pairs": len(pairs),
                     "r_obs": "n/a", "fisher_z_lo": "n/a", "fisher_z_hi": "n/a"})
        print(f"[skip] {cell:35s} {kind:18s} n={len(pairs)} (insufficient)",
              file=sys.stderr)
        return None, None
    xs = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    r = pearson_r(xs, ys)
    lo, hi = fisher_z_ci(r, len(pairs))
    rows.append({"cell": cell, "kind": kind, "n_pairs": len(pairs),
                 "r_obs": f"{r:+.4f}", "fisher_z_lo": f"{lo:+.4f}",
                 "fisher_z_hi": f"{hi:+.4f}"})
    print(f"[ok]   {cell:35s} {kind:18s} n={len(pairs):3d} "
          f"r={r:+.4f} 95% CI [{lo:+.4f}, {hi:+.4f}]")
    return r, len(pairs)


def main() -> int:
    rows: list[dict] = []
    within_rs: list[float] = []
    within_ns: list[int] = []
    cross_rs: list[float] = []
    cross_ns: list[int] = []

    fp = fovea_pairs()
    r, n = emit_row(rows, "fovea_4d_botpe", "within_candidate", fp)
    if r is not None:
        within_rs.append(r); within_ns.append(n)

    cfs_net = cfs_pairs(EXP6 / "runs" / "2026-04-19_01-30_001-phase3-reeval-top5")
    r, n = emit_row(rows, "cfs_net_4d_botpe", "within_candidate", cfs_net)
    if r is not None:
        within_rs.append(r); within_ns.append(n)

    cfs_in = cfs_pairs(EXP6 / "runs" / "2026-04-19_04-38_001-phase3-reeval-top5")
    r, n = emit_row(rows, "cfs_input_4d_botpe", "within_candidate", cfs_in)
    if r is not None:
        within_rs.append(r); within_ns.append(n)

    lm = learned_mask_pairs()
    r, n = emit_row(rows, "learned_mask_1d_grid", "within_candidate", lm)
    if r is not None:
        within_rs.append(r); within_ns.append(n)

    if within_rs:
        r_pool, lo, hi = fisher_z_pool(within_rs, within_ns)
        rows.append({
            "cell": "POOLED_within_candidate", "kind": "fisher_z_pool",
            "n_pairs": sum(within_ns), "r_obs": f"{r_pool:+.4f}",
            "fisher_z_lo": f"{lo:+.4f}", "fisher_z_hi": f"{hi:+.4f}",
        })
        print(f"\n[POOL] within-candidate         n={sum(within_ns):3d} "
              f"r={r_pool:+.4f} 95% CI [{lo:+.4f}, {hi:+.4f}]")

    print()
    for phase_label, (root, methods) in PHASES.items():
        if not root.exists():
            continue
        for method in methods:
            mdir = root / method
            if not mdir.exists():
                continue
            pp = phase_method_pairs(mdir)
            cell = f"{phase_label}_{method}"
            r, n = emit_row(rows, cell, "cross_candidate", pp)
            if r is not None:
                cross_rs.append(r); cross_ns.append(n)

    if cross_rs:
        r_pool, lo, hi = fisher_z_pool(cross_rs, cross_ns)
        rows.append({
            "cell": "POOLED_cross_candidate", "kind": "fisher_z_pool",
            "n_pairs": sum(cross_ns), "r_obs": f"{r_pool:+.4f}",
            "fisher_z_lo": f"{lo:+.4f}", "fisher_z_hi": f"{hi:+.4f}",
        })
        print(f"\n[POOL] cross-candidate          n={sum(cross_ns):3d} "
              f"r={r_pool:+.4f} 95% CI [{lo:+.4f}, {hi:+.4f}]")

    if not within_rs and not cross_rs:
        print(
            f"[fatal] no within- or cross-candidate offset pairs found under {ATLAS} "
            f"(exp-1 / exp-3 / exp-4 / exp-6). Set ATLAS_ROOT to a workspace clone "
            f"with the phase3-reeval and phase1/phase2 runs. Refusing to overwrite "
            f"the committed {OUT.name} with empty output.",
            file=sys.stderr,
        )
        return 1

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["cell", "kind", "n_pairs",
                                           "r_obs", "fisher_z_lo", "fisher_z_hi"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {len(rows)} rows to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
