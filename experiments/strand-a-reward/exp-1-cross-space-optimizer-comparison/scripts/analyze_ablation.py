"""Pre-registered TOST equivalence analysis for the paired-vs-contiguous ablation.

Locked in preregistration.md Sections 2 and 5: per-candidate gap delta = orig - mean(reeval)
(pp); paired difference d = delta_paired - delta_contig; paired bootstrap 90% CI on E[d];
equivalence iff the CI lies entirely within +/- MARGIN_PP. Run ONCE, after all 60 retrains
complete (Section 6 stopping rule). Collapse runs (< COLLAPSE_THR) are counted per arm and
reported for the noise-model discussion.
"""

import argparse
import json
from pathlib import Path

import numpy as np

COLLAPSE_THR = 0.70
MARGIN_PP = 2.0
PAIRED_OFFSETS = [10000, 10001, 10002, 20000, 20001, 20002]
CONTIG_OFFSETS = [10000, 10001, 10002, 10003, 10004, 10005]
CANDIDATES = ["2345", "5678", "0123", "6666", "8888"]
GENOME_DIR = "tmp/phase1-full/ga/seed_{cand}"


def _arm_delta(recs, arm):
    fits = [r["reeval_fitness"] for r in recs if r["arm"] == arm]
    orig = recs[0]["orig_fitness"]
    return (orig - float(np.mean(fits))) * 100.0  # gap in pp


def analyze(cands: dict, n_boot: int = 10000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    ds, dp, dc = [], [], []
    coll_p = coll_c = 0
    for recs in cands.values():
        gp, gc = _arm_delta(recs, "paired"), _arm_delta(recs, "contig")
        dp.append(gp)
        dc.append(gc)
        ds.append(gp - gc)
        coll_p += sum(
            1 for r in recs if r["arm"] == "paired" and r["reeval_fitness"] < COLLAPSE_THR
        )
        coll_c += sum(
            1 for r in recs if r["arm"] == "contig" and r["reeval_fitness"] < COLLAPSE_THR
        )
    ds = np.asarray(ds)
    boot = np.array([rng.choice(ds, size=len(ds), replace=True).mean() for _ in range(n_boot)])
    lo, hi = np.percentile(boot, [5, 95])  # 90% CI for TOST
    return {
        "k": len(ds),
        "delta_paired_pp": float(np.mean(dp)),
        "delta_contig_pp": float(np.mean(dc)),
        "d_mean_pp": float(ds.mean()),
        "d_ci90_pp": [float(lo), float(hi)],
        "margin_pp": MARGIN_PP,
        "tost_equivalent": bool(lo > -MARGIN_PP and hi < MARGIN_PP),
        "collapse_paired": int(coll_p),
        "collapse_contig": int(coll_c),
    }


def _load_from_disk() -> dict:
    cands = {}
    for c in CANDIDATES:
        d = Path(GENOME_DIR.format(cand=c))
        recs = []
        for arm, offs in (("paired", PAIRED_OFFSETS), ("contig", CONTIG_OFFSETS)):
            for off in offs:
                j = json.loads((d / f"abl_{arm}_{off}.json").read_text())
                recs.append(
                    {
                        "arm": arm,
                        "orig_fitness": j["orig_fitness"],
                        "reeval_fitness": j["reeval_fitness"],
                    }
                )
        cands[c] = recs
    return cands


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="ablation_results.json")
    a = ap.parse_args()
    out = analyze(_load_from_disk())
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
