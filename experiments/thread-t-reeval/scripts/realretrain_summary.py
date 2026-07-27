"""One-shot summary of the real-retrain anchor panel for paper Table 1 + §catalogue.

Reads:
    figures/exp6_wc_gap_cis.csv  (real_xgboost_anchor rows)
    figures/exp6_wc_c_per_cell.csv  (tabular-real rows)

Writes nothing; prints LaTeX-ready strings to stdout:
    - Per-family aggregated rows for Table 1 (collapsed across datasets)
    - Per-(instance, optimiser) rows for the appendix table
    - Per-family aggregate c values + IID-max ceiling counts for §catalogue prose

Usage:
    .venv-nb201/bin/python scripts/realretrain_summary.py
"""

from __future__ import annotations

import csv
from pathlib import Path
from statistics import mean

PAPER = Path(__file__).resolve().parent.parent
GAP_CIS_CSV = PAPER / "figures" / "exp6_wc_gap_cis.csv"
PER_CELL_C_CSV = PAPER / "figures" / "exp6_wc_c_per_cell.csv"


OPTIMISER_LABEL = {
    "bayesian_opt": "BO-TPE",
    "cma_es": "CMA-ES",
    "ga": "GA",
    "random_search": "Random Search",
}
INSTANCE_LABEL = {
    "31": ("OpenML 31", "credit-g"),
    "1067": ("OpenML 1067", "kc1"),
    "1464": ("OpenML 1464", "blood-transfusion"),
    "50": ("OpenML 50", "tic-tac-toe"),
}
INSTANCES_ORDERED = ["31", "1067", "1464", "50"]
OPTIMISERS_ORDERED = ["bayesian_opt", "cma_es", "ga", "random_search"]
FAMILY_FROM_OPT = {"bayesian_opt": "BO-TPE", "cma_es": "CMA-ES", "ga": "GA", "random_search": "RS"}


def read_real_gap_rows() -> list[dict]:
    rows = []
    with GAP_CIS_CSV.open() as f:
        for r in csv.DictReader(f):
            if r["phase"] != "real_xgboost_anchor":
                continue
            method = r["method"]
            if not method.startswith("yahpo_rbv2_xgboost_real_"):
                continue
            tail = method.removeprefix("yahpo_rbv2_xgboost_real_")
            for opt in OPTIMISERS_ORDERED:
                suffix = f"_{opt}"
                if tail.endswith(suffix):
                    instance = tail.removesuffix(suffix)
                    rows.append(
                        {
                            "instance": instance,
                            "optimiser": opt,
                            "family": FAMILY_FROM_OPT[opt],
                            "n_seeds": int(r["n_seeds"]),
                            "gap_mean_pp": 100.0 * float(r["gap_mean"]),
                            "ci_lo_pp": 100.0 * float(r["gap_ci_lo"]),
                            "ci_hi_pp": 100.0 * float(r["gap_ci_hi"]),
                        }
                    )
                    break
    return rows


def read_per_cell_c() -> list[dict]:
    rows = []
    with PER_CELL_C_CSV.open() as f:
        for r in csv.DictReader(f):
            if r["paradigm"] != "tabular-real":
                continue
            label = r["label"]
            instance = ""
            for inst in INSTANCES_ORDERED:
                if f"real {inst} " in label:
                    instance = inst
                    break
            rows.append(
                {
                    "instance": instance,
                    "family": r["family"],
                    "B": int(r["B"]),
                    "sigma_reeval": float(r["sigma_reeval"]),
                    "gap_pp": float(r["gap_pp"]),
                    "c_cell": float(r["c_cell"]),
                }
            )
    return rows


def main() -> None:
    gaps = read_real_gap_rows()
    cs = read_per_cell_c()

    print(f"=== Found {len(gaps)} gap-CI rows, {len(cs)} per-cell c rows ===\n")

    print("=== Per-(instance, optimiser) rows for appendix table ===")
    for inst in INSTANCES_ORDERED:
        for opt in OPTIMISERS_ORDERED:
            row = next((r for r in gaps if r["instance"] == inst and r["optimiser"] == opt), None)
            if row is None:
                print(f"\\texttt{{{inst}}} & {OPTIMISER_LABEL[opt]:14s} & --   & -- \\\\")
                continue
            print(
                f"\\texttt{{{inst}}} & {OPTIMISER_LABEL[opt]:14s} & "
                f"${row['gap_mean_pp']:+.1f}$ & "
                f"$[{row['ci_lo_pp']:+.1f}, {row['ci_hi_pp']:+.1f}]$ \\\\"
            )

    print("\n=== Per-family aggregated rows for Table 1 (across instances present) ===")
    for opt in OPTIMISERS_ORDERED:
        opt_rows = [r for r in gaps if r["optimiser"] == opt and r["n_seeds"] >= 5]
        if not opt_rows:
            print(f"rbv2_xgboost real (4 ds) & {OPTIMISER_LABEL[opt]:14s} & 17 & -- & 10 & -- & -- & -- \\\\")
            continue
        gap_means = [r["gap_mean_pp"] for r in opt_rows]
        across_mean = mean(gap_means)
        across_min = min(gap_means)
        across_max = max(gap_means)
        n_inst = len(opt_rows)
        print(
            f"rbv2_xgboost real ({n_inst} ds) & {OPTIMISER_LABEL[opt]:14s} & 17 & -- & 10 & -- & -- & "
            f"${across_mean:+.1f}$ $[{across_min:+.1f}, {across_max:+.1f}]^{{\\star}}$ \\\\"
        )

    print("\n=== Per-family aggregated c values + IID-max ceiling counts ===")
    if not cs:
        print("(no per-cell c data yet)")
    else:
        ceiling_count = sum(1 for r in cs if r["c_cell"] > 1.0)
        print(f"Total tabular-real cells: {len(cs)}")
        print(f"Cells exceeding IID-max ceiling (c > 1): {ceiling_count} of {len(cs)}")
        for fam in ["BO-TPE", "GA", "CMA-ES", "RS"]:
            fam_rows = [r for r in cs if r["family"] == fam]
            if not fam_rows:
                print(f"  {fam:8s}: no cells")
                continue
            c_values = [r["c_cell"] for r in fam_rows]
            c_mean = mean(c_values)
            c_min = min(c_values)
            c_max = max(c_values)
            n_above = sum(1 for c in c_values if c > 1.0)
            print(
                f"  {fam:8s}: n={len(fam_rows)} c_mean={c_mean:.2f} "
                f"[{c_min:.2f}, {c_max:.2f}] ({n_above}/{len(fam_rows)} above ceiling)"
            )

    print("\n=== Per-family across-instance mean gap (for §catalogue prose) ===")
    for fam in ["GA", "BO-TPE", "CMA-ES", "RS"]:
        fam_rows = [r for r in gaps if r["family"] == fam and r["n_seeds"] >= 5]
        if not fam_rows:
            print(f"  {fam:8s}: no cells")
            continue
        gap_means = [r["gap_mean_pp"] for r in fam_rows]
        across_mean = mean(gap_means)
        print(f"  {fam:8s}: n_inst={len(fam_rows)} mean_gap={across_mean:+.1f} pp")


if __name__ == "__main__":
    main()
