#!/usr/bin/env python3
"""Reproduce the Strand B.1 (prescribed foveation) evidence states from the
shipped supplement, as a reproducibility certificate for the thesis.

What this script *can* regenerate from a single raw file
--------------------------------------------------------
The canonical per-seed data is the ICLR-2027 supplement
``per_seed_success.csv`` (columns: ``condition``, ``seed_index``,
``eval_success_rate``). From it this script reproduces, with no hidden state:

  * the full prescribed pool  n=126  mean = 0.559  (a later sensitivity);
  * the fresh-only subset      n=120  mean = 0.550  (seed_index >= 6; the six
    phase-3 selection seeds are seed_index 0..5, mean 0.727);
  * the fixed-centre baseline  n=36   mean = 0.531  (held fixed, never rescaled);
  * the learned-gaze baseline  n=120  mean = 0.567;
  * the one-sample sign test   75/126 above the fixed-centre median (0.53);
  * the sensitivity vs-fixed-centre delta (+2.8 pp) and the fresh-vs-learned
    delta (-1.7 pp, whose sign is opposite the registered n=36 state).

Registered result and evidence ledger
-------------------------------------
The prescribed rows preserve campaign order: six selection-conditioned
re-evaluations, twelve recheck enlargements, eighteen registered additions, and
ninety later sensitivity runs. The first 36 rows therefore reconstruct the
registered prescribed arm. The adjacent ``stats_results.json`` records that
36-vs-36 H1 result explicitly and is checked here, including both denominators,
means, effect size, raw p-value, and four-test Holm correction.

Usage
-----
    python3 perrung_stats.py [PATH_TO_per_seed_success.csv]

Default path is the adjacent released ``per_seed_success.csv``.
The adjacent ``stats_results.json`` is the machine-readable evidence ledger.
"""

from __future__ import annotations

import csv
import json
import math
import statistics as st
import sys
from collections import Counter
from pathlib import Path

DEFAULT_CSV = Path(__file__).resolve().parent / "per_seed_success.csv"

# Canonical values (from the shipped stats_results.json) for the cross-check.
CANON = {
    "registered_n_prescribed": 36,
    "registered_n_fixed_centre": 36,
    "registered_mean_prescribed": 0.591111,
    "registered_mean_fixed_centre": 0.530556,
    "registered_delta_pp": 6.0556,
    "registered_hedges_g": 0.365152,
    "registered_p_raw": 0.099802,
    "registered_p_holm_four": 0.399206,
    "prescribed_t9_n126_mean": 0.559,
    "prescribed_fresh120_mean": 0.550,
    "prescribed_reeval6_mean": 0.727,
    "fixed_centre_mean": 0.531,
    "learned_gaze_mean": 0.567,
    "sign_test_k": 75,
    "sign_test_n": 126,
    "delta_vs_fixed_pp": 2.8,
    "delta_fresh_vs_learned_pp": -1.7,
}


def load(csv_path: Path) -> dict[str, list[tuple[int, float]]]:
    by_cond: dict[str, list[tuple[int, float]]] = {}
    with csv_path.open() as fh:
        for row in csv.DictReader(fh):
            by_cond.setdefault(row["condition"], []).append(
                (int(row["seed_index"]), float(row["eval_success_rate"]))
            )
    for cond in by_cond:
        by_cond[cond].sort()
    return by_cond


def check(label: str, got: float, expected: float, tol: float = 0.006) -> str:
    ok = abs(got - expected) <= tol
    return f"  {'OK ' if ok else 'XX '} {label:38s} got={got:.4f}  canonical={expected}"


def hedges_g(a: list[float], b: list[float]) -> float:
    n_a, n_b = len(a), len(b)
    pooled = math.sqrt(
        ((n_a - 1) * st.variance(a) + (n_b - 1) * st.variance(b))
        / (n_a + n_b - 2)
    )
    correction = 1 - 3 / (4 * (n_a + n_b) - 9)
    return correction * (st.mean(a) - st.mean(b)) / pooled


def mann_whitney_asymptotic(a: list[float], b: list[float]) -> tuple[float, float]:
    """Match SciPy's two-sided asymptotic Mann--Whitney test with tie and continuity correction."""
    values = a + b
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and values[order[stop]] == values[order[start]]:
            stop += 1
        rank = (start + 1 + stop) / 2
        for pos in range(start, stop):
            ranks[order[pos]] = rank
        start = stop

    n_a, n_b = len(a), len(b)
    u_a = sum(ranks[:n_a]) - n_a * (n_a + 1) / 2
    n_total = n_a + n_b
    tie_term = sum(count**3 - count for count in Counter(values).values())
    sigma = math.sqrt(
        n_a * n_b / 12 * ((n_total + 1) - tie_term / (n_total * (n_total - 1)))
    )
    z = (abs(u_a - n_a * n_b / 2) - 0.5) / sigma
    p_two_sided = math.erfc(z / math.sqrt(2))
    return u_a, p_two_sided


def main() -> int:
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CSV
    json_path = csv_path.with_name("stats_results.json")
    if not csv_path.exists():
        print(f"per-seed CSV not found: {csv_path}", file=sys.stderr)
        return 2
    if not json_path.exists():
        print(f"statistics JSON not found: {json_path}", file=sys.stderr)
        return 2
    data = load(csv_path)
    registered = json.loads(json_path.read_text())["registered_h1_36_vs_fixed_centre"]

    presc = [v for _, v in data["prescribed_t9"]]
    presc_idx = data["prescribed_t9"]
    registered_presc = presc[:36]
    fresh = [v for i, v in presc_idx if i >= 6]
    reeval6 = [v for i, v in presc_idx if i < 6]
    fixed = [v for _, v in data["fixed_centre"]]
    learned = [v for _, v in data["learned_gaze"]]

    fixed_median = st.median(fixed)
    sign_k = sum(1 for v in presc if v > fixed_median)
    registered_delta_pp = 100 * (st.mean(registered_presc) - st.mean(fixed))
    registered_g = hedges_g(registered_presc, fixed)
    registered_u, registered_p_raw = mann_whitney_asymptotic(registered_presc, fixed)
    registered_p_holm = min(1.0, 4 * registered_p_raw)

    lines = [
        f"per-seed source: {csv_path}",
        f"statistics source: {json_path}",
        check(
            "CSV registered prescribed n",
            len(registered_presc),
            CANON["registered_n_prescribed"],
            tol=0,
        ),
        check(
            "CSV registered fixed-centre n",
            len(fixed),
            CANON["registered_n_fixed_centre"],
            tol=0,
        ),
        check(
            "JSON registered prescribed n",
            registered["n_prescribed"],
            CANON["registered_n_prescribed"],
            tol=0,
        ),
        check(
            "JSON registered fixed-centre n",
            registered["n_fixed_centre"],
            CANON["registered_n_fixed_centre"],
            tol=0,
        ),
        check(
            "registered prescribed mean",
            st.mean(registered_presc),
            CANON["registered_mean_prescribed"],
            tol=0.000002,
        ),
        check(
            "registered fixed-centre mean",
            st.mean(fixed),
            CANON["registered_mean_fixed_centre"],
            tol=0.000002,
        ),
        check(
            "JSON/CSV prescribed mean",
            registered["mean_prescribed"],
            st.mean(registered_presc),
            tol=0.000001,
        ),
        check(
            "JSON/CSV fixed-centre mean",
            registered["mean_fixed_centre"],
            st.mean(fixed),
            tol=0.000001,
        ),
        check(
            "CSV/JSON registered delta (pp)",
            registered_delta_pp,
            registered["delta_pp"],
            tol=0.0001,
        ),
        check(
            "CSV/JSON registered Hedges' g",
            registered_g,
            registered["hedges_g"],
            tol=0.000001,
        ),
        check(
            "CSV/JSON registered U",
            registered_u,
            registered["U"],
            tol=0.000001,
        ),
        check(
            "CSV/JSON registered raw p",
            registered_p_raw,
            registered["p_raw"],
            tol=0.000001,
        ),
        check(
            "CSV/JSON registered four-test Holm p",
            registered_p_holm,
            registered["p_holm_four"],
            tol=0.000001,
        ),
        check(
            "prescribed pool n=126 mean",
            st.mean(presc),
            CANON["prescribed_t9_n126_mean"],
        ),
        check(
            "prescribed fresh n=120 mean",
            st.mean(fresh),
            CANON["prescribed_fresh120_mean"],
        ),
        check(
            "prescribed reeval n=6 mean",
            st.mean(reeval6),
            CANON["prescribed_reeval6_mean"],
        ),
        check("fixed_centre n=36 mean", st.mean(fixed), CANON["fixed_centre_mean"]),
        check("learned_gaze n=120 mean", st.mean(learned), CANON["learned_gaze_mean"]),
        check(
            "delta vs fixed_centre (pp)",
            100 * (st.mean(presc) - st.mean(fixed)),
            CANON["delta_vs_fixed_pp"],
            tol=0.15,
        ),
        check(
            "delta fresh vs learned (pp)",
            100 * (st.mean(fresh) - st.mean(learned)),
            CANON["delta_fresh_vs_learned_pp"],
            tol=0.15,
        ),
        f"  {'OK ' if sign_k == CANON['sign_test_k'] else 'XX '} "
        f"{'sign test k/n above 0.53':38s} got={sign_k}/{len(presc)}  "
        f"canonical={CANON['sign_test_k']}/{CANON['sign_test_n']}",
    ]
    print("\n".join(lines))
    return 0 if all("XX" not in ln for ln in lines) else 1


if __name__ == "__main__":
    raise SystemExit(main())
