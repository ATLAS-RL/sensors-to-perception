# Six-seed backfill: non-GA pixel-RL cells

**Date:** 2026-06-13 · **Campaign:** `2026-06-13_0930_sixseed-backfill-non-ga` · **Status:** CLOSED (600/600 done, 0 failures)

## Why

The paired-offset protocol (slice-01 paper, Algorithm 1) re-trains each top-$k$ candidate at
**six** fresh reeval seeds: three per offset across two offsets ($a=+10{,}000$, $b=+20{,}000$).
On disk only the **GA** cells (Phase 1 reward, Phase 2 sensory) carried all six reads; every
other pixel-RL method carried only the two sub-seed-0 reads (`reevaluation.json`,
`reevaluation_b.json`). The released analysis CSVs were therefore computed on a two-read basis
for non-GA methods, inconsistent with the protocol the paper describes and with the GA cells'
six-read values. This campaign completes every non-GA candidate to six reads so the catalogue
is computed on the protocol-faithful basis throughout.

## What ran

`scripts/backfill_sixseed_reeval.py` (the all-method generalisation of
`enqueue_tierb_reeval.py`): a flat 0..599 index maps to `(phase, method, candidate, offset)` and
shells to `scripts/reevaluate_single.py`, writing one `paired_offset_<off>.json` per
`(candidate, offset)` and short-circuiting on file existence (contract 2).

- **Phase 1** (`tmp/phase1-full`, reward weights): bayesian_opt, bohb, cma_es, extrinsic_only,
  hand_tuned, hyperband_tpe, random_search, uniform.
- **Phase 2** (`tmp/phase2`, sensory schedules): bayesian_opt, cma_es, extrinsic_only,
  hand_tuned, random_search, uniform.
- 150 candidates × 4 missing offsets (`+10001, +10002, +20001, +20002`) = **600 reevals**.

## Dispatch + result

Dispatched via `odysseus enqueue-seeds --condition sixseed_backfill --seeds 0-599 --priority 6
--prefer-worker ivantha-worker-0`. Single-index green smoke first (bayesian_opt/seed_0042 idx0,
gap +0.0701, ~101 s; file written, re-run short-circuits). worker-0 raised 4 -> 8 slots for the
reeval workload (GPU ~72-93%, VRAM ~15%, restored to 4 after drain). **600/600 done, 0 failures.**
Every non-GA candidate now has exactly six reads; ~20% of individual reads are catastrophic
collapses (fitness < 0.72), consistent with the disclosed DDQN reeval non-determinism, and the
six-read per-candidate mean is more robust to them than the prior two-read mean.

## Downstream

`paired-offset-reevaluation` analysis scripts converted to the six-read basis and all catalogue
CSVs regenerated. Headline holds (extrinsic-only/uniform win after correction; GA largest on the
reward cell at +9.0; the three search-vs-extrinsic Holm contrasts still clear). Full reconciliation
log: `papers/01-main-winners-curse-methodology/2026-07-28_aaai-2027/meta.md` (2026-06-13 entry).
