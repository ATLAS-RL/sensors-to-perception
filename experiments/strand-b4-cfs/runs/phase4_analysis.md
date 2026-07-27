# Phase 4 — Cross-campaign analysis (exp-6 CFS)

Date: 2026-04-19
Artefacts:
- Figure: `runs/phase4_figure.png` (3 panels: mean-effect, floor-lifting, WC gap catalogue)
- WC JSON: `runs/phase4_wc_catalogue.json`

## Panel A — Phase 1 mean effect (6 conditions × n=30, 25k steps)

| Condition | n | mean | CI low | CI high |
|---|---:|---:|---:|---:|
| cfs_net | 30 | 0.9633 | 0.9489 | 0.9767 |
| cfs_input | 30 | 0.9567 | 0.9400 | 0.9722 |
| pixel_baseline | 30 | 0.9500 | 0.9333 | 0.9644 |
| cfs_coupled | 30 | 0.9244 | 0.9044 | 0.9444 |
| blur_baseline | 30 | 0.9100 | 0.8778 | 0.9389 |
| cbs_baseline | 30 | 0.8567 | 0.8256 | 0.8856 |

**Gate (pre-registered):** `cfs_coupled` ≥ +0.3 Hedges' g, Holm-p < 0.05 — **not met** (g=−0.492). The coupled condition under-performs; one-at-a-time network (`cfs_net`) and input (`cfs_input`) modifications each outperform coupled and blur.

**Floor-lifting r (per-seed Δ vs matched pixel_baseline):** `cfs_net` r=−0.704 p<10⁻⁴, `cfs_input` r=−0.660 p<10⁻³, `cfs_coupled` r=−0.499 p<0.01. `blur_baseline` r=−0.097 ns, `cbs_baseline` r=−0.131 ns. Floor-lifting is **mechanism-specific** to CFS.

## Panel B — Phase 3 winner's-curse reeval (paired +10k/+20k offsets, 3 base seeds)

| Search | top-1 pre → post | gap (pre − reeval mean) | rank flip? |
|---|---|---:|---|
| cfs_net × BO (Phase 2a/3a) | trial-best → pixel-matched | +0.0219 | full 5-way flip |
| cfs_input × BO (Phase 2b/3b) | trial-29 → trial-29 | +0.0100 | partial |

**Phase 7 verification of cfs_input trial-29 at n=30:** mean=0.9633 — matches `cfs_net` default; confirms a genuine local optimum for the DCT low-pass schedule.

## Panel C — Winner's-curse gap catalogue across design spaces

Consolidation of post-reeval gaps from exp-1/3/4/6:

| Design space | Optimiser | gap |
|---|---|---:|
| exp-1 rewards (5-D) × GA | GA | +0.0390 |
| exp-1 rewards (5-D) × CMA-ES | CMA-ES | +0.0155 |
| exp-1 rewards (5-D) × BO | BO | +0.0170 |
| exp-1 rewards (5-D) × RS | RS | +0.0130 |
| exp-3 fovea (4-D) × BO | BO | +0.0200 |
| exp-4 mask (1-D β) × grid | grid | +0.0450 |
| **exp-6 cfs_net (4-D) × BO** | **BO** | **+0.0219** |
| **exp-6 cfs_input (4-D) × BO** | **BO** | **+0.0100** |

Pattern: GA and grid-on-1-D produce the largest WC gaps; BO in 4-D holds the middle range (+0.01 to +0.02). exp-6 joins the catalogue cleanly.

## Phase 5 — Horizon extension (100k steps, n≈10 per condition)

| Condition | n | mean | CI |
|---|---:|---:|---|
| cfs_net | 10 | 0.9600 | [0.9300, 0.9867] |
| pixel_baseline | 9 | 0.9556 | [0.9407, 0.9667] |
| cfs_coupled | 10 | 0.9333 | [0.9067, 0.9567] |
| cfs_input | 10 | 0.9033 | [0.8500, 0.9433] |

Welch test `cfs_net` vs `pixel_baseline` at 100k: g=+0.113, t=+0.266, p=0.79. **Advantage attenuates but remains positive sign.** Consistent with exp-2 Thread-1 (pixel-domain curricula lose edge at full horizon as the baseline saturates).

## Phase 6 — Static-mask ablation (growth removed, kernel_radius=2.5 constant, n=30, 25k steps)

| Condition | n | mean | CI | r vs pixel_baseline | Δmean |
|---|---:|---:|---|---:|---:|
| `cfs_net_static` (r=2.5) | 30 | 0.9500 | [0.9311, 0.9667] | **−0.749** (p<10⁻⁴) | **+0.0000** |
| `cfs_net` (growth 1.5→4.0) — Phase 1 | 30 | 0.9633 | [0.9489, 0.9767] | −0.704 | +0.0133 |
| `pixel_baseline` — Phase 1 | 30 | 0.9500 | [0.9333, 0.9644] | — | (ref) |

**Cleanest dissociation of the study.** Removing the growth schedule collapses the +1.33 pp mean effect to 0.0 pp, yet the floor-lifting correlation strengthens (r=−0.749 vs −0.704 with growth). Capacity constraint drives floor-lifting; growth drives mean gain. These are separable mechanisms.

## Outcome classification (per PLAN.md scale-escalation table)

- Headline positive (A): **not met** — no condition clears g≥0.5.
- Moderate positive (B): **not met** — best condition (`cfs_net`) is g=+0.307, Holm-p=0.47.
- **Null with mechanism-specific floor-lifting (C): met** — 3/5 CFS conditions show r<−0.5, 0/2 non-CFS conditions do. Plus clean growth-vs-capacity dissociation in Phase 6.

→ Publication framing: **"Floor-lifting as a mechanism-specific signature of frequency-domain capacity constraint."** This is a methods / negative-with-insight paper — workshop or ML4H / RLDM venue. Not a headline result, but cleaner than a pure null because Phase 6 ablation delivers a falsifiable mechanism claim.

## Cross-project falsification of the universal floor-lifting hypothesis

Prediction from exp-2 Part 2: floor-lifting (r<−0.5 per-seed) is a universal property of *any* representational regulariser in DRL.

**Falsified here.** Blur and CBS — both legitimate representational regularisers — show r=−0.097 and r=−0.131 respectively at n=30. Only frequency-domain (DCT) and receptive-field-constraint (kernel mask) curricula produce the distributional fingerprint. The signature is mechanism-specific, not universal.

## Thesis integration (Chapter 7, tentative)

- **Chapter 7.1** — motivation: wrong-domain hypothesis on Part-2 null.
- **Chapter 7.2** — three-part novelty claim: (i) first RF-growth curriculum in DRL, (ii) first DCT band-pass curriculum in DRL, (iii) first coupled input×network curriculum.
- **Chapter 7.3** — headline: `cfs_net` and `cfs_input` match `pixel_baseline`; `cfs_coupled` under-performs.
- **Chapter 7.4** — floor-lifting taxonomy refined: NOT universal, IS mechanism-specific.
- **Chapter 7.5** — growth-vs-capacity ablation (Phase 6).
- **Chapter 7.6** — WC catalogue closes the four-design-space story (adds to Parts 1/3/4).
- **Chapter 7.7** — limitations + Craftax-only caveat + future work (multi-env transfer).

## Next steps

1. Draft thesis Ch. 7 from the section outline above.
2. Extract publication-ready versions of the 3 panels (SVG + 300dpi PNG) into `thesis/figures/`.
3. Promote Phase 6's growth-vs-capacity dissociation into the paper's headline finding.

---

## Addendum 2026-07-12: floor-lifting taxonomy RETRACTED (audit F2)

**Provenance.** All Phase 1-7 training results above stand (per-seed results.json
untouched). The 2026-07-12 commit changes analysis code only:
`exp6/analysis/floor_lifting.py:60` and the two coupled computations in
`scripts/build_thesis_csvs.py`.

The taxonomy in this file correlated the baseline with Δ = treat − baseline, a coupled
statistic with null expectation ≈ −0.71 (cov(x, y−x) = cov(x,y) − var(x)). Every r in
the tables above therefore measures distance-from-baseline-coupling, not floor-lifting.
Corrected uncoupled r(pixel_baseline, treatment), n=30 per condition:

| condition | coupled r (retracted) | uncoupled r | p |
|---|---|---|---|
| blur_baseline | −0.097 | +0.434 | 0.017 |
| cbs_baseline | −0.131 | +0.416 | 0.022 |
| cfs_coupled | −0.499 | +0.239 | 0.204 |
| cfs_input | −0.660 | +0.121 | 0.526 |
| cfs_net | −0.704 | +0.136 | 0.474 |
| cfs_net_static | −0.749 | −0.234 | 0.212 |

No condition shows a significant negative association: the "CFS-specific floor-lifting"
and the Phase-6 "mechanism dissociation" readings are unsupported. What the old ordering
ranked is baseline-treatment seed coupling (anchors track the baseline seed-for-seed;
CFS conditions decouple). Mean-effect results (gate failures, g values, the Phase-6
static-mask mean collapse to 0.00 pp) are unaffected. `floor_lifting_table` now returns
the uncoupled statistic as `r` and the old one as `r_coupled`; the thesis Strand B.4
chapter and summary tables were corrected the same day.
