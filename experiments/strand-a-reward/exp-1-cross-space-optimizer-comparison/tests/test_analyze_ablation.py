"""Slice-01 ablation: pre-registered TOST equivalence analysis.

Locked in preregistration.md Sections 2 and 5: per-candidate gap delta = orig - mean(reeval);
paired difference d = delta_paired - delta_contig; paired bootstrap 90% CI on E[d];
equivalence iff the CI lies within +/- 2 pp. Collapse runs (< 0.70) are counted.
"""

import importlib

m = importlib.import_module("scripts.analyze_ablation")


def _mk(orig, paired_fits, contig_fits):
    recs = []
    for f in paired_fits:
        recs.append({"arm": "paired", "orig_fitness": orig, "reeval_fitness": f})
    for f in contig_fits:
        recs.append({"arm": "contig", "orig_fitness": orig, "reeval_fitness": f})
    return recs


def test_equivalent_when_arms_identical():
    cands = {c: _mk(0.83, [0.78] * 6, [0.78] * 6) for c in ["a", "b", "c", "d", "e"]}
    out = m.analyze(cands, n_boot=2000, seed=0)
    assert abs(out["d_mean_pp"]) < 1e-6
    assert out["tost_equivalent"] is True


def test_collapse_counted():
    cands = {"a": _mk(0.83, [0.78, 0.78, 0.55, 0.78, 0.78, 0.78], [0.78] * 6)}
    out = m.analyze(cands, n_boot=500, seed=0)
    assert out["collapse_paired"] == 1 and out["collapse_contig"] == 0


def test_non_equivalent_when_large_gap():
    cands = {c: _mk(0.83, [0.80] * 6, [0.75] * 6) for c in ["a", "b", "c", "d", "e"]}
    out = m.analyze(cands, n_boot=2000, seed=0)
    assert out["tost_equivalent"] is False
