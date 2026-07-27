# Phase 1 GA ground-truth validation (30-seed reeval)

| Field   | Value |
|---------|-------|
| Date    | 2026-05-07 |
| Project | exp-1-cross-space-optimizer-comparison |
| Status  | dispatched |
| Worker  | ivantha-worker-1 (RTX 3090, locked clocks @ 1300/8001 MHz) |

## Why

Validates the 2-seed paired-offset gap estimate (existing `reevaluation.json` + `reevaluation_b.json` per candidate) against a 30-seed ground-truth on three representative GA candidates from the closed Phase 1 5-D reward-weight cell. Adds the empirical complement to the AutoML 2026 paper's analytical $\tau^2 = 0$ argument in §2.3.

Three candidates span the optimisation-phase fitness range:

| Rank by `best_fitness` | orig seed | best_fitness |
|---|---|---|
| 1 | 2345 | 0.8313 |
| 8 | 1234 | 0.8200 |
| 15 | 0456 | 0.7861 |

## What changed

No code changes to `reevaluate_single.py`. New dispatch script `scripts/enqueue_phase1_ga_groundtruth.sh` (this run) and analysis `scripts/analyze_groundtruth.py` (post-run).

## Command

```bash
cd /Users/ivantha/workspace/atlas-rl/exp-1-cross-space-optimizer-comparison
bash scripts/enqueue_phase1_ga_groundtruth.sh \
    2>&1 | tee runs/2026-05-07_09-02_019-phase1-ga-groundtruth-30seed/dispatch.log
```

Each task is one `reevaluate_single.py` invocation pinned to `ivantha-worker-1` (`--exclude-workers ivantha-worker-0`), priority 5, with deterministic `--condition phase1-ga-gt30_seed_<orig>_off_<offset>` for idempotency.

- Artefacts: `tmp/phase1-full/ga/seed_{2345,1234,0456}/groundtruth_seed_<NNNNN>.json` (30 files per candidate, 90 total).

## Configuration

| Parameter | Value |
|-----------|-------|
| Candidates | rank-1=seed_2345, rank-8=seed_1234, rank-15=seed_0456 (15-seed GA top, mid, bottom) |
| Reeval offsets | +30000..+30029 (30 fresh, disjoint from existing +10000/+20000) |
| Per-candidate seed count | 30 (vs existing 2 in `reevaluation.json` + `reevaluation_b.json`) |
| Total runs | 90 |
| Training episodes | 100 (matches existing reeval CLI) |
| Eval episodes | 80 |
| Max steps per episode | 500 |
| Device | cuda |
| Worker pin | ivantha-worker-1 only |
| Concurrency cap | bumped 2 → 6 mid-run (after GPU headroom check: 460 MB/task, 22 GB free) |
| Estimated wall-clock | ~30 min total (first ~25% at 2-conc, remainder at 6-conc) |
| Estimated GPU-hours | ~4 |

## Results

Per-candidate brackets at $n = 6$ (paper's design protocol):

| Candidate | Paired-offset gap (n=6) | 30-seed gap (n=30) | Brackets? |
|---|---|---|---|
| rank-1 (seed 2345) | +14.79 pp [+11.21, +19.50] | +7.09 pp [+5.87, +8.39] | no |
| rank-8 (seed 1234) | +22.66 pp [+13.92, +31.84] | +19.78 pp [+17.12, +22.35] | yes |
| rank-15 (seed 0456) | +10.60 pp [+5.92, +15.31] | +12.74 pp [+9.63, +16.18] | yes |

Cell-level (full GA cell, n=15 candidates × n=6 paired): **+8.99 pp [+6.10, +12.21]**, vs paper's catalogued +8.8 pp [+5.9, +12.3]. Delta +0.19 pp; headline robust.

Bootstrap-from-30 simulation predicts ~89% bracket rate at n=6; observed 2/3 within sampling tolerance.

Followed up the original 90-run dispatch with a 60-run n=6 backfill (4 new seeds × 15 candidates) so the catalogue's 5-D reward-weight GA cell now has the full n=6 paired-offset that the paper claims.

See `analysis.md` and `figures/groundtruth_validation.pdf`. The §2.3 paragraph in `papers/02-main-winners-curse-methodology/2026-05-14_automl-2026/main.tex` carries the empirical complement.
