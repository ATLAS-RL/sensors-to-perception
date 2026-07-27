"""σ-invariance ablation: run rbv2_xgboost instance 16 × 4 optimisers at four
noise-injection scales σ ∈ {0.01, 0.02, 0.05, 0.10} on the deterministic YAHPO
surrogate. Wraps run_rbv2_xgboost_cell.py and aggregates per-(σ, optimiser)
gap means + bootstrap CIs + per-cell c-coefficient.

Output:
    figures/exp6_wc_sigma_sweep.csv
        sigma, optimiser, n_seeds, mean_gap_pp, gap_ci_lo_pp, gap_ci_hi_pp,
        sigma_reeval_emp, c_family

Per-(σ, optimiser) cell runs are cached at:
    tmp/sigma_sweep_<sigma>/yahpo_rbv2_xgboost_<instance>_<optimiser>/seed_<NNNN>/
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

PAPER_DIR = Path(__file__).resolve().parent.parent
RUNNER = PAPER_DIR / "scripts" / "run_rbv2_xgboost_cell.py"
PYTHON = sys.executable
OUT_CSV = PAPER_DIR / "figures" / "exp6_wc_sigma_sweep.csv"

SIGMAS = [0.01, 0.02, 0.05, 0.10]
OPTIMISERS = ["bayesian_opt", "cma_es", "ga", "random_search"]
INSTANCE = "16"
SEEDS = list(range(10))
BUDGET = 50
TWO_LOG_B = 2.0 * np.log(BUDGET)


def cell_dir(sigma: float, optimiser: str) -> Path:
    return (
        PAPER_DIR
        / f"tmp/sigma_sweep_{sigma:.2f}"
        / f"yahpo_rbv2_xgboost_{INSTANCE}_{optimiser}"
    )


def run_one(seed: int, optimiser: str, sigma: float) -> None:
    out_dir = f"tmp/sigma_sweep_{sigma:.2f}"
    cmd = [
        str(PYTHON),
        str(RUNNER),
        "--seed", str(seed),
        "--budget", str(BUDGET),
        "--instance", INSTANCE,
        "--optimiser", optimiser,
        "--sigma-search", str(sigma),
        "--sigma-reeval", str(sigma),
        "--output-dir", out_dir,
    ]
    res = subprocess.run(
        cmd, cwd=PAPER_DIR, check=False, capture_output=True, text=True
    )
    if res.returncode != 0:
        print(f"FAIL σ={sigma:.2f} opt={optimiser} seed={seed}", file=sys.stderr)
        print(res.stderr, file=sys.stderr)
        sys.exit(1)


def aggregate_cell(sigma: float, optimiser: str) -> tuple[np.ndarray, np.ndarray]:
    """Per-seed (mean_gap, mean_reeval_std) across the cell's seed_* dirs."""
    cdir = cell_dir(sigma, optimiser)
    gaps: list[float] = []
    reeval_stds: list[float] = []
    for seed_dir in sorted(cdir.glob("seed_*")):
        a_path = seed_dir / "reevaluation.json"
        b_path = seed_dir / "reevaluation_b.json"
        if not (a_path.exists() and b_path.exists()):
            continue
        a = json.loads(a_path.read_text())
        b = json.loads(b_path.read_text())
        gaps.append((a["gap"] + b["gap"]) / 2.0)
        samples = list(a["reeval_samples"]) + list(b["reeval_samples"])
        reeval_stds.append(float(np.std(samples, ddof=1)))
    return np.asarray(gaps), np.asarray(reeval_stds)


def bootstrap_ci(values: np.ndarray, n_boot: int = 10_000,
                 alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(n_boot, len(values)))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def main() -> int:
    n_cells = len(SIGMAS) * len(OPTIMISERS) * len(SEEDS)
    print(f"=== σ-sweep: {len(SIGMAS)} σ × {len(OPTIMISERS)} opt × {len(SEEDS)} seeds = {n_cells} runs ===")

    done = 0
    for sigma in SIGMAS:
        for opt in OPTIMISERS:
            for seed in SEEDS:
                seed_dir = cell_dir(sigma, opt) / f"seed_{seed:04d}"
                if (seed_dir / "results.json").exists():
                    done += 1
                    continue
                run_one(seed, opt, sigma)
                done += 1
                if done % 10 == 0:
                    print(f"  {done}/{n_cells} runs complete")

    print(f"\n=== aggregating per-(σ, optimiser) ===")
    rows = []
    for sigma in SIGMAS:
        for opt in OPTIMISERS:
            gaps, reeval_stds = aggregate_cell(sigma, opt)
            if len(gaps) == 0:
                print(f"  EMPTY σ={sigma:.2f} opt={opt}", file=sys.stderr)
                continue
            mean_gap = float(gaps.mean())
            ci_lo, ci_hi = bootstrap_ci(gaps)
            mean_reeval_std = float(reeval_stds.mean())
            c = mean_gap / (mean_reeval_std * np.sqrt(TWO_LOG_B)) if mean_reeval_std > 0 else float("nan")
            rows.append({
                "sigma": f"{sigma:.2f}",
                "optimiser": opt,
                "n_seeds": len(gaps),
                "mean_gap_pp": f"{mean_gap * 100:+.3f}",
                "gap_ci_lo_pp": f"{ci_lo * 100:+.3f}",
                "gap_ci_hi_pp": f"{ci_hi * 100:+.3f}",
                "sigma_reeval_emp": f"{mean_reeval_std:.4f}",
                "c_family": f"{c:.3f}",
            })

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {OUT_CSV}")

    print(f"\n=== summary: per-σ family ordering ===")
    print(f"{'sigma':<6} {'opt':<14} n  gap (pp)         c_family  Δc vs σ=0.02")
    baseline_c = {r["optimiser"]: float(r["c_family"]) for r in rows if r["sigma"] == "0.02"}
    for r in rows:
        c = float(r["c_family"])
        delta = c - baseline_c.get(r["optimiser"], float("nan"))
        print(
            f"{r['sigma']:<6} {r['optimiser']:<14} {r['n_seeds']:2d} "
            f"{r['mean_gap_pp']:>8s} [{r['gap_ci_lo_pp']:>7s}, {r['gap_ci_hi_pp']:>7s}]  "
            f"{c:>7.3f}   {delta:+.3f}"
        )

    print(f"\n=== ordering check ===")
    ordering_preserved = True
    for sigma in SIGMAS:
        sigma_str = f"{sigma:.2f}"
        cs = {r["optimiser"]: float(r["c_family"]) for r in rows if r["sigma"] == sigma_str}
        ordered = sorted(cs.items(), key=lambda x: -x[1])
        names = [name for name, _ in ordered]
        print(f"  σ={sigma_str}: {' > '.join(f'{n} ({cs[n]:.2f})' for n in names)}")
        if names != ["ga", "cma_es", "bayesian_opt", "random_search"] and names != ["ga", "bayesian_opt", "cma_es", "random_search"]:
            ordering_preserved = False
    if ordering_preserved:
        print("  RESULT: GA-largest / RS-smallest ordering preserved across σ ∈ [0.01, 0.10]")
    else:
        print("  RESULT: ordering NOT preserved, recast E7 as boundary-condition paragraph (see plan Risks)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
