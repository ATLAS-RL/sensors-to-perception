"""Holm grid recompute for GA at n=6 paired-offset (paper Table 2 update).

For the AutoML 2026 paper, the Phase 1 GA cell was backfilled from n=2 to n=6
paired-offset per candidate (see exp1 commit 065d561). This script recomputes
the 6 GA-related contrasts in Table 2 at the new sampling, keeping non-GA
contrasts at their existing n=2 raw p values (only their raw p is read from the
paper, not recomputed). Holm-Bonferroni correction is then applied across all
21 pairs.

Output: runs/2026-05-07_09-02_019-phase1-ga-groundtruth-30seed/holm_recomputed.md
- 21-row updated Table 2 ready to paste
- Abstract / §2.3 / Figure 1 caption numbers
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TMP_DIR = PROJECT_ROOT / "tmp" / "phase1-full"
CAMPAIGN_DIR = PROJECT_ROOT / "runs" / "2026-05-07_09-02_019-phase1-ga-groundtruth-30seed"
OUT_PATH = CAMPAIGN_DIR / "holm_recomputed.md"

METHOD_LABEL = {
    "ga": "GA",
    "cma_es": "CMA-ES",
    "bayesian_opt": "Bayesian Opt (TPE)",
    "random_search": "Random Search",
    "extrinsic_only": "Extrinsic Only",
    "hand_tuned": "Hand-tuned",
    "uniform": "Uniform",
}

PAIRED_FILES_BASE = ["reevaluation.json", "reevaluation_b.json"]
PAIRED_FILES_GA_EXTRA = [f"paired_offset_{o}.json" for o in [10001, 10002, 20001, 20002]]


def _load_gap(path: Path) -> float:
    raw = path.read_bytes().rstrip(b"\x00").decode("utf-8")
    return float(json.loads(raw)["gap"])


def _per_candidate_gaps(method: str) -> np.ndarray:
    method_dir = TMP_DIR / method
    files_to_load = list(PAIRED_FILES_BASE)
    if method == "ga":
        files_to_load += PAIRED_FILES_GA_EXTRA
    candidate_means = []
    for seed_dir in sorted(method_dir.glob("seed_*")):
        gaps = []
        for fname in files_to_load:
            f = seed_dir / fname
            if f.exists():
                gaps.append(_load_gap(f))
        if gaps:
            candidate_means.append(float(np.mean(gaps)))
    return np.array(candidate_means)


def _hedges_g(x: np.ndarray, y: np.ndarray) -> float:
    nx, ny = len(x), len(y)
    sx2, sy2 = float(np.var(x, ddof=1)), float(np.var(y, ddof=1))
    s_pool = np.sqrt(((nx - 1) * sx2 + (ny - 1) * sy2) / (nx + ny - 2))
    if s_pool == 0:
        return float("nan")
    d = (float(x.mean()) - float(y.mean())) / s_pool
    J = 1 - 3 / (4 * (nx + ny) - 9)
    return float(J * d)


def _bootstrap_ci(values: np.ndarray, *, n_bootstrap: int, rng: np.random.Generator):
    n = len(values)
    if n < 2:
        m = float(values.mean()) if n else float("nan")
        return m, m, m
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    samples = values[idx].mean(axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return float(values.mean()), float(lo), float(hi)


# Paper's Table 2: 21 pairs in the order they appear (sorted by raw p ascending in the paper).
# Non-GA pairs carry the paper's published delta_pp / hedges_g / raw_p; GA rows are recomputed.
PAPER_PAIRS = [
    {"a": "bayesian_opt", "b": "extrinsic_only", "delta_pp": +4.3, "g": +1.81, "raw_p": 4.5e-5},
    {"a": "cma_es", "b": "extrinsic_only", "delta_pp": +4.2, "g": +1.67, "raw_p": 1.0e-4},
    {"a": "ga", "b": "extrinsic_only", "delta_pp": None, "g": None, "raw_p": None},
    {"a": "ga", "b": "hand_tuned", "delta_pp": None, "g": None, "raw_p": None},
    {"a": "ga", "b": "uniform", "delta_pp": None, "g": None, "raw_p": None},
    {"a": "random_search", "b": "extrinsic_only", "delta_pp": +4.9, "g": +1.35, "raw_p": 0.0088},
    {"a": "ga", "b": "cma_es", "delta_pp": None, "g": None, "raw_p": None},
    {"a": "ga", "b": "bayesian_opt", "delta_pp": None, "g": None, "raw_p": None},
    {"a": "random_search", "b": "hand_tuned", "delta_pp": +7.2, "g": +1.00, "raw_p": 0.0345},
    {"a": "bayesian_opt", "b": "hand_tuned", "delta_pp": +6.6, "g": +1.11, "raw_p": 0.0394},
    {"a": "cma_es", "b": "hand_tuned", "delta_pp": +6.6, "g": +1.09, "raw_p": 0.0413},
    {"a": "random_search", "b": "uniform", "delta_pp": +7.9, "g": +0.94, "raw_p": 0.0485},
    {"a": "bayesian_opt", "b": "uniform", "delta_pp": +7.2, "g": +1.03, "raw_p": 0.0566},
    {"a": "cma_es", "b": "uniform", "delta_pp": +7.2, "g": +1.01, "raw_p": 0.0588},
    {"a": "ga", "b": "random_search", "delta_pp": None, "g": None, "raw_p": None},
    {"a": "extrinsic_only", "b": "uniform", "delta_pp": +2.9, "g": +0.38, "raw_p": 0.399},
    {"a": "extrinsic_only", "b": "hand_tuned", "delta_pp": +2.3, "g": +0.36, "raw_p": 0.423},
    {"a": "cma_es", "b": "random_search", "delta_pp": -0.7, "g": -0.18, "raw_p": 0.685},
    {"a": "bayesian_opt", "b": "random_search", "delta_pp": -0.6, "g": -0.17, "raw_p": 0.709},
    {"a": "uniform", "b": "hand_tuned", "delta_pp": -0.6, "g": -0.06, "raw_p": 0.886},
    {"a": "bayesian_opt", "b": "cma_es", "delta_pp": +0.1, "g": +0.02, "raw_p": 0.950},
]


def _holm_correct(rows):
    indexed = list(enumerate(rows))
    indexed.sort(key=lambda kv: kv[1]["raw_p"])
    k = len(rows)
    running_max = 0.0
    for rank, (_, row) in enumerate(indexed):
        adj = min(1.0, row["raw_p"] * (k - rank))
        running_max = max(running_max, adj)
        row["holm_p"] = running_max


def _format_p(p: float) -> str:
    if p < 1e-3:
        return (
            f"${p:.1e}$".replace("e-0", "e-")
            .replace("e+0", "e+")
            .replace("e-", " \\times 10^{-")
            .replace("$ \\times", "$ \\times")
            .rstrip("$")
            + "}$"
        )
    return f"${p:.4f}$"


def _format_p_simple(p: float) -> str:
    if p < 1e-3:
        mantissa = p / 10 ** np.floor(np.log10(p))
        exp = int(np.floor(np.log10(p)))
        return f"${mantissa:.1f} \\times 10^{{{exp}}}$"
    return f"${p:.4f}$"


def main() -> int:
    rng = np.random.default_rng(20260507)
    gaps = {m: _per_candidate_gaps(m) for m in METHOD_LABEL}
    print(
        f"GA n_candidates={len(gaps['ga'])}, mean_gap_pct={gaps['ga'].mean()*100:.3f}, "
        f"std={gaps['ga'].std(ddof=1)*100:.3f}"
    )
    for m, arr in gaps.items():
        if m != "ga":
            print(f"{m} n={len(arr)} mean_gap_pct={arr.mean()*100:.3f}")

    ga_mean, ga_lo, ga_hi = _bootstrap_ci(gaps["ga"], n_bootstrap=10_000, rng=rng)

    rows = []
    for entry in PAPER_PAIRS:
        if entry["delta_pp"] is None:
            x = gaps[entry["a"]]
            y = gaps[entry["b"]]
            delta_pp = (x.mean() - y.mean()) * 100
            g = _hedges_g(x, y)
            t_stat, p_two = stats.ttest_ind(x, y, equal_var=False)
            rows.append(
                {
                    "a": METHOD_LABEL[entry["a"]],
                    "b": METHOD_LABEL[entry["b"]],
                    "delta_pp": float(delta_pp),
                    "g": float(g),
                    "raw_p": float(p_two),
                    "n_a": len(x),
                    "n_b": len(y),
                    "recomputed": True,
                }
            )
        else:
            rows.append(
                {
                    "a": METHOD_LABEL[entry["a"]],
                    "b": METHOD_LABEL[entry["b"]],
                    "delta_pp": entry["delta_pp"],
                    "g": entry["g"],
                    "raw_p": entry["raw_p"],
                    "n_a": None,
                    "n_b": None,
                    "recomputed": False,
                }
            )

    _holm_correct(rows)
    rows_sorted = sorted(rows, key=lambda r: r["raw_p"])

    md = ["# Holm grid recompute (GA at n=6 paired-offset)", ""]
    md.append(
        f"Generated by `scripts/holm_recompute_ga.py`. GA recomputed at n=6 paired-offset across "
        f"{len(gaps['ga'])} candidates; non-GA rows keep paper-published delta/g/raw_p (n=2 sampling)."
    )
    md.append("")
    md.append("## Cell-level GA mean gap (n=15 candidates × n=6 paired-offset)")
    md.append("")
    md.append(f"- Mean gap: **{ga_mean*100:+.2f} pp [{ga_lo*100:+.2f}, {ga_hi*100:+.2f}]**")
    md.append(
        f"- 1-decimal form for paper: **{ga_mean*100:+.1f} pp [{ga_lo*100:+.1f}, {ga_hi*100:+.1f}]**"
    )
    md.append("")
    md.append("## Updated Table 2 (sorted by raw p)")
    md.append("")
    md.append("| Method A | Method B | Δ mean-gap (pp) | Hedges' g | raw p | Holm p | source |")
    md.append("|---|---|---|---|---|---|---|")
    for r in rows_sorted:
        survives = r["holm_p"] < 0.05
        delta_str = f"{r['delta_pp']:+.1f}"
        g_str = f"{r['g']:+.2f}"
        raw_p_str = _format_p_simple(r["raw_p"])
        holm_p_str = f"**{r['holm_p']:.4f}**" if survives else f"{r['holm_p']:.3f}"
        src = "n=6" if r["recomputed"] else "n=2 (paper)"
        md.append(
            f"| {r['a']} | {r['b']} | {delta_str} | {g_str} | {raw_p_str} | {holm_p_str} | {src} |"
        )
    md.append("")
    md.append("## Paper-update numbers")
    md.append("")

    ga_ext = next(r for r in rows if r["a"] == "GA" and r["b"] == "Extrinsic Only")
    md.append(f"- **Abstract** GA Holm contrast: `+{ga_ext['delta_pp']:.1f}` (was +8.6)")
    md.append(
        f"- **§2.3 statistical battery** GA: `g = {ga_ext['g']:+.2f}, p_Holm = {ga_ext['holm_p']:.4f}, "
        f"Δ = +{ga_ext['delta_pp']:.1f}~pp` (was g=+1.57, p_Holm=0.0036, Δ=+8.6)"
    )
    md.append(
        f"- **§2.3 bootstrap CI** GA gap: `+{ga_mean*100:.1f}~pp [+{ga_lo*100:.1f}, +{ga_hi*100:.1f}]` "
        f"(was +8.8 [+5.9, +12.3])"
    )
    md.append(
        f"- **Table 1 GA row**: `+{ga_mean*100:.1f}` `[+{ga_lo*100:.1f}, +{ga_hi*100:.1f}]` "
        f"(was +8.8 [+5.9, +12.3])"
    )
    md.append(f"- **§3 5-D paragraph**: `+{ga_mean*100:.1f}~pp gap` (was +8.8)")
    md.append(
        f"- **Figure 1 caption** GA: `g = {ga_ext['g']:+.2f}` (was +1.57), "
        f"`p_Holm = {ga_ext['holm_p']:.4f}` (was 0.0036)"
    )
    md.append(
        f"- **Figure 1 slope CSV** GA post_mean: `0.817 - {ga_mean:.4f} = {0.817 - ga_mean:.3f}` "
        "(was 0.721)"
    )
    md.append("")
    md.append("## Survivors at α=0.05")
    survivors = [r for r in rows_sorted if r["holm_p"] < 0.05]
    for r in survivors:
        md.append(
            f"- {r['a']} vs {r['b']}: Δ={r['delta_pp']:+.1f} pp, g={r['g']:+.2f}, "
            f"Holm p={r['holm_p']:.4f}"
        )

    OUT_PATH.write_text("\n".join(md) + "\n")
    print(f"[wrote] {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
