#!/usr/bin/env python3
"""PLAN5 Thread 2 — within-training trajectory localisation.

For each (pixel_baseline, treatment) paired pool in Plans 3 and 4, reads
per-checkpoint success rates from results.json (5k/10k/15k/20k/25k for 25k
runs; 5k..100k for Plan 5's 100k runs). Stratifies each pool by the median
of the *final* pixel_baseline SR into floor vs ceiling halves. Plots the
mean Δ-SR trajectory with 95% bootstrap bands for each (plan × stratum),
and emits per-checkpoint sigma-ratio curves.

Emits two PDFs into thesis/figures/:
  - plan34_trajectory_floor.pdf    — floor-half Δ-SR trajectory
  - plan34_trajectory_ceiling.pdf  — ceiling-half Δ-SR trajectory

Reports t* (earliest step where floor Δ-SR bootstrap band excludes zero
positive side) and t' (earliest step where ceiling band excludes zero
negative side) for each plan.

Usage:
    .venv/bin/python scripts/analyze_trajectories.py
"""

from __future__ import annotations

import glob
import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
from atlas_commons import THESIS_COLORS, apply_thesis_style

# Paths
HERE = Path(__file__).resolve().parent  # exp-2/scripts
EXP2 = HERE.parent  # exp-2
REPO_ROOT = EXP2.parent  # atlas-rl
THESIS_FIGS = REPO_ROOT / "thesis" / "figures"

# Shared palette (mirrors atlas-commons THESIS_COLORS).
HEX = {
    "blue": THESIS_COLORS["blue"],
    "red": THESIS_COLORS["red"],
    "green": THESIS_COLORS["green"],
    "orange": THESIS_COLORS["orange"],
    "grey": THESIS_COLORS["grey"],
    "redTint": "#fce0e4",
    "blueTint": "#d6e0f0",
}

apply_thesis_style()


@dataclass
class Pool:
    name: str
    campaigns: list[Path]
    baseline: str
    treatment: str
    color: str
    # Populated by load():
    pairs: dict = field(
        default_factory=dict
    )  # seed -> {"base_traj": [(step, sr)], "treat_traj": ...}
    checkpoints: list[int] = field(default_factory=list)  # union of timestep values


def _load_results(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _seed_trajectory(seed_dir: Path) -> list[tuple[int, float]]:
    """Return sorted (timestep, success_rate_pct) for a seed's checkpoints +
    final eval."""
    res = _load_results(seed_dir / "results.json")
    if res is None:
        return []
    out: list[tuple[int, float]] = []
    for c in res.get("checkpoint_evals", []):
        ts = int(c["timestep"])
        sr = 100.0 * float(c["success_rate"])
        out.append((ts, sr))
    # Include final eval as the highest-timestep sample. total_steps is approx.
    total = int(res.get("total_steps") or 0)
    final_sr = 100.0 * float(res.get("eval_success_rate", float("nan")))
    if total > 0 and not any(ts == total or abs(ts - total) < 2 for ts, _ in out):
        # Pad to a canonical total if present.
        out.append((total, final_sr))
    out.sort(key=lambda x: x[0])
    return out


def _collect(pool: Pool) -> None:
    base_data: dict[int, list[tuple[int, float]]] = {}
    treat_data: dict[int, list[tuple[int, float]]] = {}
    for camp in pool.campaigns:
        for d in sorted(glob.glob(str(camp / "seeds" / f"{pool.baseline}_seed_*"))):
            p = Path(d)
            try:
                seed = int(p.name.split("_")[-1])
            except ValueError:
                continue
            traj = _seed_trajectory(p)
            if traj:
                base_data[seed] = traj
        for d in sorted(glob.glob(str(camp / "seeds" / f"{pool.treatment}_seed_*"))):
            p = Path(d)
            try:
                seed = int(p.name.split("_")[-1])
            except ValueError:
                continue
            traj = _seed_trajectory(p)
            if traj:
                treat_data[seed] = traj
    paired = sorted(set(base_data).intersection(treat_data))
    pool.pairs = {s: {"base": base_data[s], "treat": treat_data[s]} for s in paired}
    # Checkpoints: union of timesteps present in any baseline trajectory,
    # restricted to those also present in >= 2 baseline trajectories so
    # the cross-seed mean is meaningful.
    ts_counts: dict[int, int] = {}
    for s in paired:
        for ts, _ in base_data[s]:
            ts_counts[ts] = ts_counts.get(ts, 0) + 1
    pool.checkpoints = sorted(ts for ts, n in ts_counts.items() if n >= max(2, len(paired) // 2))


def _sr_at(traj: list[tuple[int, float]], target: int, tol: int = 2500) -> float | None:
    """Return SR at the closest timestep within tolerance, else None."""
    if not traj:
        return None
    best = min(traj, key=lambda x: abs(x[0] - target))
    return best[1] if abs(best[0] - target) <= tol else None


def _delta_traj(pool: Pool, seeds: list[int]) -> dict[int, list[float]]:
    """Return {timestep: [Δ per seed]} using only seeds in the argument."""
    out: dict[int, list[float]] = {ts: [] for ts in pool.checkpoints}
    for s in seeds:
        base = pool.pairs[s]["base"]
        treat = pool.pairs[s]["treat"]
        for ts in pool.checkpoints:
            b = _sr_at(base, ts)
            t = _sr_at(treat, ts)
            if b is not None and t is not None:
                out[ts].append(t - b)
    return out


def _bootstrap_mean_ci(vals: list[float], n_boot: int = 1000, rng_seed: int = 42):
    import random

    if len(vals) < 2:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(rng_seed)
    means = []
    n = len(vals)
    for _ in range(n_boot):
        sample = [vals[rng.randrange(n)] for _ in range(n)]
        means.append(statistics.mean(sample))
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot)]
    return statistics.mean(vals), lo, hi


def _sigma_ratio_traj(pool: Pool, seeds: list[int]) -> dict[int, float]:
    """Per-checkpoint sigma(treat)/sigma(base)."""
    out: dict[int, float] = {}
    for ts in pool.checkpoints:
        xs, ys = [], []
        for s in seeds:
            b = _sr_at(pool.pairs[s]["base"], ts)
            t = _sr_at(pool.pairs[s]["treat"], ts)
            if b is not None and t is not None:
                xs.append(b)
                ys.append(t)
        if len(xs) >= 3:
            sx = statistics.pstdev(xs)
            sy = statistics.pstdev(ys)
            out[ts] = (sy / sx) if sx > 0 else float("nan")
        else:
            out[ts] = float("nan")
    return out


def _stratify(pool: Pool) -> tuple[list[int], list[int]]:
    """Median-split by final baseline SR. Lower-half = floor, upper-half = ceiling."""
    final_sr = {}
    for s, d in pool.pairs.items():
        # Use last checkpoint of baseline as proxy for final SR.
        final_sr[s] = d["base"][-1][1] if d["base"] else float("nan")
    seeds = sorted(final_sr, key=lambda s: final_sr[s])
    mid = len(seeds) // 2
    floor_seeds = seeds[:mid]
    ceil_seeds = seeds[-mid:]  # exclude median if odd n
    return floor_seeds, ceil_seeds


def _crossing_step(
    pool: Pool,
    seeds: list[int],
    sign: str,
) -> int | None:
    """First timestep where the bootstrap CI excludes 0 in the specified
    direction. sign='pos' requires lo > 0; sign='neg' requires hi < 0."""
    dt = _delta_traj(pool, seeds)
    for ts in pool.checkpoints:
        mean, lo, hi = _bootstrap_mean_ci(dt[ts])
        if sign == "pos" and lo > 0:
            return ts
        if sign == "neg" and hi < 0:
            return ts
    return None


def plot_trajectory(
    pools: list[Pool],
    seed_selector,
    title: str,
    out_path: Path,
    expected_sign: str,
):
    fig, (ax_delta, ax_sigma) = plt.subplots(
        2, 1, figsize=(6.0, 4.8), sharex=True, height_ratios=[2, 1]
    )
    for pool in pools:
        seeds = seed_selector(pool)
        if len(seeds) < 2:
            continue
        dt = _delta_traj(pool, seeds)
        steps, means, los, his = [], [], [], []
        for ts in pool.checkpoints:
            mean, lo, hi = _bootstrap_mean_ci(dt[ts])
            if mean == mean:  # not NaN
                steps.append(ts)
                means.append(mean)
                los.append(lo)
                his.append(hi)
        ax_delta.fill_between(steps, los, his, color=pool.color, alpha=0.18)
        ax_delta.plot(
            steps, means, color=pool.color, marker="o", ms=3, label=f"{pool.name} (n={len(seeds)})"
        )

        sr = _sigma_ratio_traj(pool, seeds)
        sr_steps = [ts for ts in pool.checkpoints if sr.get(ts) == sr.get(ts)]
        sr_vals = [sr[ts] for ts in sr_steps]
        ax_sigma.plot(sr_steps, sr_vals, color=pool.color, marker="s", ms=3)

    ax_delta.axhline(0, color=HEX["grey"], lw=0.8, ls="--")
    ax_delta.set_ylabel(r"$\Delta$ SR (pp) [treatment $-$ pixel\_baseline]")
    ax_delta.set_title(title)
    ax_delta.legend(loc="best", frameon=False)

    ax_sigma.axhline(1.0, color=HEX["grey"], lw=0.8, ls="--")
    ax_sigma.set_ylabel(r"$\sigma$-ratio")
    ax_sigma.set_xlabel("training step")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main():
    pools = [
        Pool(
            name="Plan 3 aux\\_w1.0",
            campaigns=[
                EXP2 / "runs" / "2026-04-14_00-50_plan3-a1-aux-prediction",
                EXP2 / "runs" / "2026-04-14_22-15_plan3-a1-n10-confirm",
                EXP2 / "runs" / "2026-04-15_08-55_plan3-a1-n15-extend",
            ],
            baseline="pixel_baseline",
            treatment="aux_w1.0",
            color=HEX["blue"],
        ),
        Pool(
            name="Plan 4 progwd\\_abs10k",
            campaigns=[
                EXP2 / "runs" / "2026-04-15_16-55_plan4-a1",
                EXP2 / "runs" / "2026-04-15_23-10_plan4-a2-progwd-extend",
            ],
            baseline="pixel_baseline",
            treatment="progwd_abs10k",
            color=HEX["red"],
        ),
    ]

    for p in pools:
        _collect(p)

    print("Pool sizes:")
    for p in pools:
        print(f"  {p.name}: n_paired={len(p.pairs)}  checkpoints={p.checkpoints}")

    THESIS_FIGS.mkdir(parents=True, exist_ok=True)
    floor_path = THESIS_FIGS / "plan34_trajectory_floor.pdf"
    ceil_path = THESIS_FIGS / "plan34_trajectory_ceiling.pdf"

    plot_trajectory(
        pools,
        seed_selector=lambda p: _stratify(p)[0],
        title=r"Floor-half seeds (low-performing pixel baseline): $\Delta$-SR trajectory",
        out_path=floor_path,
        expected_sign="pos",
    )
    plot_trajectory(
        pools,
        seed_selector=lambda p: _stratify(p)[1],
        title=r"Ceiling-half seeds (high-performing pixel baseline): $\Delta$-SR trajectory",
        out_path=ceil_path,
        expected_sign="neg",
    )
    print(f"[ok] wrote {floor_path}")
    print(f"[ok] wrote {ceil_path}")

    # Crossing steps
    print("\nCrossing analysis (earliest step where bootstrap band excludes 0):")
    for p in pools:
        floor_seeds, ceil_seeds = _stratify(p)
        t_star = _crossing_step(p, floor_seeds, "pos")
        t_prime = _crossing_step(p, ceil_seeds, "neg")
        print(
            f"  {p.name}: floor t*={t_star}  ceiling t'={t_prime}  (floor n={len(floor_seeds)} ceiling n={len(ceil_seeds)})"
        )

    # Per-checkpoint numeric summary for report
    print("\nPer-checkpoint means and sigma-ratios:")
    for p in pools:
        floor_seeds, ceil_seeds = _stratify(p)
        print(f"\n  {p.name}")
        print(f"    floor n={len(floor_seeds)}:")
        dt_f = _delta_traj(p, floor_seeds)
        sr_f = _sigma_ratio_traj(p, floor_seeds)
        for ts in p.checkpoints:
            vals = dt_f[ts]
            if vals:
                m, lo, hi = _bootstrap_mean_ci(vals)
                print(
                    f"      step {ts:>6d}: mean Δ = {m:+6.2f}pp  [95% {lo:+6.2f}, {hi:+6.2f}]  σ-ratio={sr_f.get(ts, float('nan')):5.2f}"
                )
        print(f"    ceiling n={len(ceil_seeds)}:")
        dt_c = _delta_traj(p, ceil_seeds)
        sr_c = _sigma_ratio_traj(p, ceil_seeds)
        for ts in p.checkpoints:
            vals = dt_c[ts]
            if vals:
                m, lo, hi = _bootstrap_mean_ci(vals)
                print(
                    f"      step {ts:>6d}: mean Δ = {m:+6.2f}pp  [95% {lo:+6.2f}, {hi:+6.2f}]  σ-ratio={sr_c.get(ts, float('nan')):5.2f}"
                )


if __name__ == "__main__":
    main()
