# phase6: cfs-net-static-r2.5

| Field | Value |
|---|---|
| Date | 2026-04-19 |
| Project | exp-6-cortical-frequency-scaffolding |
| Status | submitted |
| Worker | ivantha-worker-0 |
| Device | cuda |
| Conditions | ['cfs_net'] |
| Seeds (n) | [42, 123, 456, 789, 1337, 2026, 7, 99, 314, 1618, 1997061688, 805191185, 944753526, 490456439, 430409188, 1769450061, 577054978, 824001043, 1095310416, 1218551369, 545313614, 1401941103, 2066460028, 1784468997, 1603982938, 98099339, 138683752, 517590401, 840957478, 1316158055] (30) |
| Timesteps | 25000 |
| Total runs | 30 |

## Why
Dissociate the two mechanisms bundled into Phase-1 `cfs_net`: (i) the **capacity constraint** (sub-kernel mask on the first conv layer) and (ii) the **growth schedule** that interpolates the active radius from $\rho=1.5$ to $\rho=4.0$ over training. If mean-effect and floor-lifting decouple when the schedule is removed, the two mechanisms are separable at the mechanism level, not just at the outcome level (see `05-strand-b4-cfs.tex:147-181`).

Condition: `cfs_net_static` with $\rho$ pinned at $2.5$ (mid-curriculum) for the entire run. Baselines for comparison: Phase-1 `cfs_net` (growth) and Phase-1 `pixel_baseline` — both at the same 30-seed list.

## What Changed
See `diff.patch`.

## Command
```bash
odysseus dispatch \
    --project exp-6-cortical-frequency-scaffolding \
    --workers ivantha-worker-0 --max-per-worker 2 \
    --commands-file runs/2026-04-19_05-17_001-phase6-cfs-net-static-r2.5/tasks.txt
```

Raw per-seed results: `runs/2026-04-19_05-17_001-phase6-cfs-net-static-r2.5/seeds/<condition>_seed_<NNNN>/results.json`

## Results

All 30/30 seeds completed. Metric: top-level `eval_success_rate` per seed (final 30-episode deterministic pixel-only eval at 25 000 steps).

### Mean-effect vs `pixel_baseline` (Phase 1 main run, same 30 seeds)

| Condition | n | mean | 95% bootstrap CI | Δ vs baseline | Hedges' g | Welch-t $p$ |
|---|---:|---:|---:|---:|---:|---:|
| `cfs_net_static` ($\rho=2.5$) | 30 | 0.9500 | [0.9311, 0.9667] | +0.000 pp | 0.000 | 1.000 |
| `cfs_net` (growth, Phase 1 ref) | 30 | 0.9633 | [0.9489, 0.9767] | +1.33 pp | +0.307 | 0.234 |
| `pixel_baseline` (Phase 1 ref) | 30 | 0.9500 | [0.9333, 0.9644] | — | — | — |

### Floor-lifting signature $r(\texttt{pixel\_baseline}, \Delta)$

| Condition | n | Pearson $r$ | $p$ |
|---|---:|---:|---:|
| `cfs_net_static` | 30 | **−0.749** | $< 10^{-4}$ |
| `cfs_net` (growth, Phase 1 ref) | 30 | −0.704 | $< 10^{-4}$ |

Removing the growth schedule collapses the Phase-1 mean-effect gap to exactly zero ($\Delta = 0.000$ pp) while the floor-lifting signature is preserved and mildly strengthens (from $-0.704$ to $-0.749$). The capacity constraint alone is sufficient for the distributional floor-lifting signal; the growth schedule contributes the (modest) mean-effect signal. The two mechanisms are separable.

**Gate:** PIVOT — mean-effect gate fails ($\Delta = 0$ pp, no lift over baseline) but the floor-lifting signature is preserved and the target dissociation is established. The ablation succeeds at the *mechanism* level, not the outcome level, which is the pre-registered point of the ablation (see methodology at `thesis/chapters/methodology/05-strand-b4-cfs.tex:75`).

## Next
No further runs. Phase 6 closes the Strand B.4 experimental programme. Findings are consolidated in `thesis/chapters/evaluation/05-strand-b4-cfs.tex:147-181` and contribute the static-mask row to the cross-part winner's-curse and floor-lifting catalogues.

---

## Addendum 2026-07-12: dissociation claim retracted (audit F2)

The mean-effect result stands: cfs_net_static Δ = 0.00 pp vs pixel_baseline (n=30), so
the growth schedule, not the capacity constraint, carries cfs_net's modest mean gain.
The distributional half of this run's original conclusion ("floor-lifting preserved at
r = −0.749 under the static mask; the two mechanisms are separable") is retracted:
r(baseline, Δ) is a coupled statistic with null expectation ≈ −0.71, and a static mask
with zero mean effect producing coupled r ≈ −0.75 is exactly the null prediction. The
corrected uncoupled r(baseline, static) = −0.234 (p = 0.21, ns). See
`runs/phase4_analysis.md` addendum for the full corrected taxonomy.
