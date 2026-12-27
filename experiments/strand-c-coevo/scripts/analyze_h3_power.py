"""Illustrative row-level simulation only. It cannot calibrate C-H3.

The simulated rows omit dependence within optimiser trajectories. The
historical row permutation p-value used a different statistic and sensory axis.

Hold the observed bin assignments fixed and add Gaussian noise to a planted
checkerboard pattern. Report the fraction of simulated datasets for which the
row shuffle rejects at the specified level.

Usage:
    uv run python scripts/analyze_h3_power.py \
        --phase1-dir tmp/phase1 \
        --out tmp/phase3-simulation \
        --n-mc 200 --n-perm 200 --seed 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np

from exp5.analysis.interaction_analysis import (
    summarize_x_halves,
    two_way_anova,
)


def load_phase1_evals(phase1_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Mirror analyze_phase3._collect_phase1_evals."""
    xs, fs = [], []
    for rj in sorted(phase1_dir.glob("*/seed_*/results.json")):
        d = json.loads(rj.read_text())
        if d["method"] in ("extrinsic_only", "uniform", "hand_tuned"):
            continue
        for rec in d.get("history", []):
            if "x" in rec and len(rec["x"]) == 18:
                xs.append(rec["x"])
                fs.append(rec["fitness"])
    return np.asarray(fs, dtype=float), np.asarray(xs, dtype=float)


def _bin_quantile(x: np.ndarray, n_bins: int) -> np.ndarray:
    if np.allclose(x, x[0]):
        return np.zeros_like(x, dtype=int)
    qs = np.quantile(x, np.linspace(0, 1, n_bins + 1))
    return np.clip(np.digitize(x, qs[1:-1], right=False), 0, n_bins - 1)


def _simulated_shuffle_p(
    fitnesses: np.ndarray,
    reward_summary: np.ndarray,
    sensory_summary: np.ndarray,
    bins_reward: int = 4,
    bins_sensory: int = 4,
    n_permutations: int = 2000,
    seed: int = 0,
) -> float:
    """Shuffle simulated outcomes' sensory labels only.

    Applied to observed rows this would erase the sensory main effect as well
    as any interaction and ignore dependence within optimizer trajectories.

    Randomly reshuffles the sensory-bin assignment while holding reward bins
    fixed, and counts the fraction of permuted samples whose interaction SS
    exceeds the observed interaction SS.
    """
    rng = np.random.default_rng(seed)
    fitnesses = np.asarray(fitnesses, dtype=float)
    reward_summary = np.asarray(reward_summary, dtype=float)
    sensory_summary = np.asarray(sensory_summary, dtype=float)
    obs = two_way_anova(fitnesses, reward_summary, sensory_summary, bins_reward, bins_sensory)

    count = 0
    for _ in range(n_permutations):
        perm = rng.permutation(len(sensory_summary))
        r = two_way_anova(
            fitnesses,
            reward_summary,
            sensory_summary[perm],
            bins_reward,
            bins_sensory,
        )
        if r.ss_interaction >= obs.ss_interaction:
            count += 1
    return (count + 1) / (n_permutations + 1)


def simulate_under_h1(
    r_bins: np.ndarray,
    s_bins: np.ndarray,
    base_mean: float,
    residual_std: float,
    target_eta_sq_int: float,
    n_bins_r: int,
    n_bins_s: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate fitness values under an H1 with planted interaction.

    The target sets the nominal signal-to-noise ratio. On unbalanced grids
    some of the checkerboard can be absorbed by the additive model.
    """
    n = len(r_bins)
    # checkerboard pattern {-1, +1} indexed by (r_bin + s_bin) parity, rescaled
    # so planted interaction SS is controlled.
    pattern = ((r_bins + s_bins) % 2) * 2.0 - 1.0  # in {-1, +1}

    # Compute residual-std contribution and desired SS for interaction.
    # ss_total ≈ residual_std^2 * n
    ss_total_target = residual_std**2 * n / (1.0 - target_eta_sq_int)
    ss_int_target = target_eta_sq_int * ss_total_target
    # Pattern has unit amplitude → if we scale by `amp`, its SS contribution is
    # amp^2 * (pattern^2).sum() = amp^2 * n. We want amp^2 * n = ss_int_target.
    amp = float(np.sqrt(ss_int_target / n))

    noise = rng.normal(0.0, residual_std, size=n)
    y = base_mean + amp * pattern + noise
    return y


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase1-dir", type=Path, default=Path("tmp/phase1"))
    parser.add_argument("--out", type=Path, default=Path("tmp/phase3-simulation"))
    parser.add_argument(
        "--targets",
        default="0.001,0.002,0.003,0.005,0.01,0.02,0.05",
        help="Planted η²_interaction values.",
    )
    parser.add_argument("--n-mc", type=int, default=200, help="Monte-Carlo iterations per target.")
    parser.add_argument(
        "--n-perm", type=int, default=200, help="Permutations per ANOVA call (inner)."
    )
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bins-reward", type=int, default=4)
    parser.add_argument("--bins-sensory", type=int, default=4)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    fs, xs = load_phase1_evals(args.phase1_dir)
    print(f"Loaded {len(fs)} evals from {args.phase1_dir}")
    r_sum, s_sum = summarize_x_halves(xs)
    r_bins = _bin_quantile(r_sum, args.bins_reward)
    s_bins = _bin_quantile(s_sum, args.bins_sensory)

    # Observed anova to calibrate residual scale.
    obs = two_way_anova(
        fs, r_sum, s_sum, bins_reward=args.bins_reward, bins_sensory=args.bins_sensory
    )
    base_mean = float(np.mean(fs))
    residual_std = float(np.sqrt(obs.ss_residual / obs.df_residual))
    print(f"base_mean = {base_mean:.4f}, residual_std = {residual_std:.4f}")
    print(f"observed η²_int = {obs.eta_sq_interaction:.5f}")

    targets = [float(t) for t in args.targets.split(",")]
    power_table: List[dict] = []
    for target in targets:
        rejections = 0
        realised_etas: List[float] = []
        for _ in range(args.n_mc):
            y = simulate_under_h1(
                r_bins,
                s_bins,
                base_mean,
                residual_std,
                target,
                args.bins_reward,
                args.bins_sensory,
                rng,
            )
            p = _simulated_shuffle_p(
                y,
                r_sum,
                s_sum,
                bins_reward=args.bins_reward,
                bins_sensory=args.bins_sensory,
                n_permutations=args.n_perm,
                seed=int(rng.integers(0, 2**31 - 1)),
            )
            if p < args.alpha:
                rejections += 1
            # also record realised eta (sanity check that we planted the right size)
            sim_anova = two_way_anova(
                y,
                r_sum,
                s_sum,
                bins_reward=args.bins_reward,
                bins_sensory=args.bins_sensory,
            )
            realised_etas.append(sim_anova.eta_sq_interaction)
        power = rejections / args.n_mc
        power_table.append(
            {
                "target_eta_sq_interaction": target,
                "realised_eta_mean": float(np.mean(realised_etas)),
                "realised_eta_std": float(np.std(realised_etas)),
                "n_mc": args.n_mc,
                "n_perm_per_mc": args.n_perm,
                "alpha": args.alpha,
                "rejections": rejections,
                "power": power,
            }
        )
        print(
            f"η²_int={target:.3f}  realised={np.mean(realised_etas):.4f}  "
            f"power={power:.3f}  (rejections {rejections}/{args.n_mc})"
        )

    # MDE (minimum detectable effect) at 80% power — interpolate.
    sorted_rows = sorted(power_table, key=lambda r: r["target_eta_sq_interaction"])
    mde = None
    if sorted_rows[0]["power"] >= 0.80:
        # Already above 80% at smallest target; MDE is at most that.
        mde = float(sorted_rows[0]["target_eta_sq_interaction"])
    else:
        for i in range(1, len(sorted_rows)):
            p_prev, p_cur = sorted_rows[i - 1]["power"], sorted_rows[i]["power"]
            e_prev = sorted_rows[i - 1]["target_eta_sq_interaction"]
            e_cur = sorted_rows[i]["target_eta_sq_interaction"]
            if p_prev < 0.80 <= p_cur:
                mde = float(e_prev + (0.80 - p_prev) * (e_cur - e_prev) / (p_cur - p_prev))
                break

    summary = {
        "phase1_dir": str(args.phase1_dir),
        "n_obs": len(fs),
        "n_cells": obs.n_cells,
        "base_mean": base_mean,
        "residual_std": residual_std,
        "observed_eta_sq_interaction": float(obs.eta_sq_interaction),
        "scope": "Simulated rows only. No trajectory-level calibration for C-H3.",
        "power_table": power_table,
        "mde_80pct_power": mde,
    }
    (args.out / "h3_power.json").write_text(json.dumps(summary, indent=2))

    md = [
        "# Row-level simulation (exploratory only)",
        "",
        f"n_obs = {len(fs)} ({args.bins_reward}×{args.bins_sensory} binning, {obs.n_cells} occupied cells)",
        f"residual std = {residual_std:.4f}",
        f"observed η²_interaction = {obs.eta_sq_interaction:.5f}",
        "",
        "Plant a checkerboard interaction with the target η² and "
        f"run {args.n_mc} simulated datasets per target and the same permutation "
        f"test with α = {args.alpha}. Power = fraction of simulations that reject the null.",
        "",
        "| Target η²_int | Realised η² (mean ± std) | Rejections | Power |",
        "|--------------:|:------------------------|-----------:|------:|",
    ]
    for row in power_table:
        md.append(
            f"| {row['target_eta_sq_interaction']:.3f} "
            f"| {row['realised_eta_mean']:.4f} ± {row['realised_eta_std']:.4f} "
            f"| {row['rejections']}/{row['n_mc']} "
            f"| {row['power']:.3f} |"
        )
    mde_text = f"η² ≤ {mde:.4f}" if mde is not None else "not reached within tested range"
    md += [
        "",
        f"**Minimum detectable effect at 80% power:** {mde_text}",
        f"**Observed η²_interaction:** {obs.eta_sq_interaction:.5f}",
        "",
        "## Interpretation",
        "",
        summary["scope"],
    ]
    (args.out / "h3_power.md").write_text("\n".join(md) + "\n")

    # Keep the simulation separate from historical thesis inputs.
    try:
        import csv as _csv

        csv_path = args.out / "exp5_h3_power.csv"

        # Single CSV: power-curve rows + a header-comment-style first row of
        # reference markers (observed eta, MDE) appended as separate columns
        # broadcast on every row (constant). Reading row 1 in pgfplots gives
        # the marker x-positions for vertical reference lines.
        with csv_path.open("w", newline="") as fh:
            w = _csv.writer(fh)
            w.writerow(["target_eta_sq", "power", "observed_eta", "mde_eta", "power_threshold"])
            mde_val = mde if mde is not None else float("nan")
            obs_eta = float(obs.eta_sq_interaction)
            for row in power_table:
                w.writerow(
                    [
                        float(row["target_eta_sq_interaction"]),
                        float(row["power"]),
                        obs_eta,
                        mde_val,
                        0.80,
                    ]
                )
        print(f"[csv] {csv_path}")
    except Exception as exc:
        print(f"[csv] failed to write exp5_h3_power.csv: {exc}")

    # Optional plot.
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from atlas_commons import (
            THESIS_COLORS,
            apply_thesis_style,
            custom,
            save_figure,
        )

        apply_thesis_style()

        xs_ = [r["target_eta_sq_interaction"] for r in power_table]
        ys_ = [r["power"] for r in power_table]
        # Source canvas = on-page size for bare \includegraphics{...}:
        # 0.85 × \textwidth ≈ 3.514 in, 0.62 aspect.
        fig, ax = plt.subplots(figsize=custom(3.514, 0.62))
        ax.plot(xs_, ys_, "o-", color=THESIS_COLORS["blue"], linewidth=1.4)
        ax.axhline(0.80, ls="--", color=THESIS_COLORS["grey"], alpha=0.6, label="80 % power")
        ax.axvline(
            obs.eta_sq_interaction,
            ls=":",
            color=THESIS_COLORS["red"],
            alpha=0.8,
            label=f"observed η² = {obs.eta_sq_interaction:.4f}",
        )
        if mde is not None:
            ax.axvline(
                mde, ls="-.", color=THESIS_COLORS["green"], alpha=0.8, label=f"MDE ≈ {mde:.3f}"
            )
        ax.set_xscale("log")
        ax.set_xlabel("planted η²_interaction")
        ax.set_ylabel("detection rate (power)")
        ax.set_title(f"Simulated rows (n={len(fs)}, α={args.alpha})")
        ax.set_ylim(-0.03, 1.03)
        ax.legend(loc="lower right")
        fig.tight_layout()
        save_figure(fig, args.out / "h3_power")
        print(f"Wrote {args.out}/h3_power.pdf")
    except ImportError:
        pass

    print(f"\nWrote {args.out}/h3_power.{{json,md}}")
    if mde is not None:
        print(f"MDE at 80% power: η² ≈ {mde:.4f}  (observed: {obs.eta_sq_interaction:.5f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
