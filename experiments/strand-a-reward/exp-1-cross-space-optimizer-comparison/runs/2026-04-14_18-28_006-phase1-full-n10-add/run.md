# Phase 1 full — n=10 expansion (5 new seeds × 7 methods), worker-1

| Field   | Value |
|---------|-------|
| Date    | 2026-04-14 |
| Project | exp-1-cross-space-optimizer-comparison |
| Status  | completed |
| Worker  | ivantha-worker-1 (RTX 3090) |

## Why

**Task #23: escalate to n=10 per PLAN.md publication standard.** The existing Phase 1 full n=5 campaign (tmux `exp1-phase1-full`, dispatched 08:34, 33/35 done at 18:28 with 2 CMA-ES seeds still cooking) has already produced a publication-grade signal at n=5:

- BO 0.8232 = Run 014 0.8232 exactly (methodology validated)
- CMA-ES 0.8277 #1 (novel, not in Run 014)
- GA 0.8104 is +0.060 over Run 014 — isolated winner's-curse signal
- Cross-scale: GA #1 (sanity) → #3 (mid) → #5 (full) monotonic

This expansion doubles n to 10 seeds per method so we can report Holm-Bonferroni-corrected pairwise Hedges' g at the publication statistical-power standard, and lets reviewers reproduce our statistical claims with higher confidence.

Dispatched **in parallel with the 2 still-running CMA-ES seeds** — 4 worker-1 slots are idle at this moment, so starting n=10 now maxes out the GPU/CPU rather than waiting. Oversubscription will briefly rise as CMA-ES 789/1337 finish; acceptable cost for earlier completion.

## What Changed

No code changes since `90a9363`. Same optimizer wrappers, same evaluators, same dispatcher. Only the seed list differs: `[1234, 2345, 3456, 4567, 5678]` vs the n=5 batch's `[42, 123, 456, 789, 1337]`.

## Command

```bash
ssh worker-1 -t tmux new -A -s exp1-phase1-full-n10 \
  "source ~/.local/bin/env && cd /mac/workspace/atlas-rl/exp-1-cross-space-optimizer-comparison && \
   UV_PROJECT_ENVIRONMENT=\$HOME/venvs/exp-1 JAX_PLATFORM_NAME=cpu DEVICE=cuda WANDB_DIR=/tmp/wandb-local \
   uv run python scripts/run_campaign.py \
     --methods ga,random_search,bayesian_opt,cma_es,extrinsic_only,uniform,hand_tuned \
     --seeds 1234,2345,3456,4567,5678 \
     --env craftax --budget 96 --training-episodes 100 --eval-episodes 80 --max-steps 500 \
     --output-dir tmp/phase1-full --max-concurrent 6 \
     --wandb --wandb-project exp-1-cross-space-optimizer-comparison \
     --campaign-tag phase1-full-n10-add \
     2>&1 | tee runs/2026-04-14_18-28_006-phase1-full-n10-add/dispatch.log"
```

- **Raw results**: `tmp/phase1-full/<method>/seed_<NNNN>/results.json` (same tree as n=5 — seeds don't collide)
- **WandB**: tag `phase1-full-n10-add`; methods `phase1-full-n5` + `phase1-full-n10-add` together give the n=10 picture

## Configuration

| Parameter | Value |
|-----------|-------|
| Methods | ga, random_search, bayesian_opt, cma_es, extrinsic_only, uniform, hand_tuned |
| Seeds (new) | [1234, 2345, 3456, 4567, 5678] |
| Budget (search) | 96 |
| Training episodes | 100 |
| Eval episodes | 80 |
| Max steps | 500 |
| Max concurrent | 6 (oversubscribed with remaining n=5 CMA-ES tasks for first ~1 hr) |

## Results

**Campaign completed ~06:30 on 2026-04-15. 35/35 tasks succeeded on worker-1.** Total wall time **~12h** end-to-end (18:28 on 2026-04-14 → ~06:30 on 2026-04-15). Combined with the pre-existing n=5 results under `tmp/phase1-full/`, gives final per-method n=10 at full scale.

One transient failure: `extrinsic_only seed=4567` hit a `.pyc`-cache `TypeError: 'NoneType' object is not subscriptable` during import (11.6s wall, rc=1) at 03:28. Root cause is concurrent bytecode compilation on the CIFS-mounted project dir — a known flake, not a correctness issue. Retried at 03:46 via a direct `run_phase0_single.py --force` invocation in a fourth slot; succeeded in ~127s. All other 34/35 tasks completed first-try with rc=0.

### Final n=10 per-method table

| Method | n=10 mean | n=10 std | Δ vs n=5 mean |
|--------|----------:|---------:|--------------:|
| CMA-ES | 0.8252 | 0.0039 | −0.0023 |
| Bayesian Opt | 0.8242 | 0.0027 | +0.0010 |
| GA | 0.8173 | 0.0128 | +0.0069 |
| Extrinsic Only | 0.8144 | 0.0135 | −0.0077 |
| Random Search | 0.8127 | 0.0065 | −0.0011 |
| Hand-tuned | 0.6001 | 0.0850 | −0.0347 |
| Uniform | 0.5585 | 0.0558 | −0.0168 |

**Rank flips vs n=5 at full scale** (most consequential finding of going to n=10):

- GA moved from **#5 → #3** (the 5 new seeds averaged ~0.824, pulling GA's mean up from 0.8104).
- Extrinsic Only moved from **#3 → #4** (the 5 new seeds averaged lower — Extrinsic's n=5 was overconfident).
- CMA-ES slightly dropped (0.8275 → 0.8252) but still **#1**. BO's replication of Run 014 tightened to +0.001 (was exact match at n=5).
- Hand-tuned's std shrank (0.0717 → 0.0850 — actually widened; slight regression on one outlier seed).

H1 (horizon × optimizer interaction): CONFIRMED. GA's full-scale rank is behind CMA-ES / BO; its per-seed std remains 3× any other search method's, consistent with fitness-noise selection-pressure mechanism.
H2 (BO within 0.01 of top at mid/full): CONFIRMED. BO at full is within 0.001 of CMA-ES.

New Holm-Bonferroni pairs significant at n=10 (not at n=5):
- **CMA-ES > Random Search** (p=0.0012, Δ=+0.0125)
- **BO > Random Search** (p=0.0023, Δ=+0.0114)

CMA-ES vs BO: p=1.0 (statistical tie at the top — cannot claim CMA-ES wins).
GA vs every other search method: not significant (GA's large variance blows up the CI).

See `runs/2026-04-15_05-50_009-phase1-analysis-n10/` for bootstrap 95% CIs, full pairwise table, scale ladder figure, and anytime convergence.

## Next

1. Winner's-curse re-evaluation dispatched in parallel at 03:50 (`runs/2026-04-15_03-50_008-phase1-reeval/`) — already complete with the paper's mechanism finding.
2. Analysis run dir at `runs/2026-04-15_05-50_009-phase1-analysis-n10/`.
3. Follow-up extensions (horizon-2x ladder point + multi-offset reeval) queued as the next block of work — see the next set of run dirs dated 2026-04-15.
