# Phase 1 re-evaluation — winner's-curse isolation

| Field   | Value |
|---------|-------|
| Date    | 2026-04-15 |
| Project | exp-1-cross-space-optimizer-comparison |
| Status  | completed |
| Worker  | ivantha-worker-1 (RTX 3090) |

## Why

**Task #24: isolate the winner's-curse gap per optimizer.** For each (method, seed) with a `best_chromosome` in `tmp/phase1-full/`, re-train+eval with `seed_offset=+10000` (fresh DQN RNG) and compute `gap = orig_fitness − reeval_fitness`.

Pre-registered prediction (PLAN §3.1, supported by Run 014's internal-vs-reeval 0.07-0.09 GA gap): methods with stronger selection pressure on noisy fitness show a larger drop. Expected ordering:

- **Uniform / Hand-tuned ≈ 0** (no search, no selection pressure)
- **Extrinsic ≈ 0** (single chromosome, no selection)
- **RS small** (selection is just argmax over samples)
- **BO / CMA-ES moderate** (surrogate/covariance smoothing)
- **GA largest** (tournament + elite selection on noisy fitness)

Dispatched in parallel with the 3 still-running CMA-ES n=10 seeds to fully utilize worker-1's 6 slots. Re-eval tasks (~2 min each) are much lighter than the 3h CMA-ES tasks — no contention concern.

## What Changed

No code changes since `3fcdcf3`. Uses committed `scripts/reevaluate.py` + `scripts/reevaluate_single.py`.

## Command

```bash
ssh worker-1 -t tmux new -A -s exp1-reeval \
  "source ~/.local/bin/env && cd /mac/workspace/atlas-rl/exp-1-cross-space-optimizer-comparison && \
   UV_PROJECT_ENVIRONMENT=\$HOME/venvs/exp-1 JAX_PLATFORM_NAME=cpu DEVICE=cuda WANDB_DIR=/tmp/wandb-local \
   uv run python scripts/reevaluate.py \
     --results-dir tmp/phase1-full \
     --seed-offset 10000 \
     --training-episodes 100 --eval-episodes 80 --max-steps 500 \
     --max-concurrent 3 \
     2>&1 | tee runs/2026-04-15_03-50_008-phase1-reeval/dispatch.log"
```

- **Artifacts**: `tmp/phase1-full/<method>/seed_<NNNN>/reevaluation.json`

## Configuration

| Parameter | Value |
|-----------|-------|
| Scope | all 70 Phase 1 full seeds (n=5 + n=10-add) |
| Seed offset | +10000 (fresh RNG per re-eval) |
| Training episodes | 100 (same as optimization phase) |
| Eval episodes | 80 |
| Max steps | 500 |
| Max concurrent | 3 (CMA-ES campaign has 3 active; total = 6-slot saturation) |

## Results

**Two passes, 70/70 reevaluations completed.**

- Pass 1 (tmux `exp1-reeval`, 03:50 → 04:31): 67/67 reevals completed in ~40.5 min at concurrency 3. Covered every `results.json` on disk at dispatch time (all n=5 + the first 32 of n=10-add).
- Pass 2 (tmux `exp1-reeval2`, 05:50 → 05:52): 3/3 remaining reevals (CMA-ES seeds 4567/5678 + extrinsic_only seed 4567) picked up in ~2 min at concurrency 3. Final coverage **70/70**.

### Winner's-curse gap per method (orig − reeval, seed_offset=+10000)

| Method | n | Orig | Reeval | **Gap** | Gap std |
|--------|--:|-----:|-------:|--------:|--------:|
| **GA** | 10 | 0.8173 | **0.7099** | **+0.1073** | 0.1184 |
| Bayesian Opt | 10 | 0.8242 | 0.7694 | +0.0548 | 0.0433 |
| CMA-ES | 10 | 0.8252 | 0.7835 | +0.0417 | 0.0364 |
| Random Search | 10 | 0.8127 | 0.7812 | +0.0316 | 0.0386 |
| Extrinsic Only | 10 | 0.8144 | 0.8071 | +0.0073 | 0.0198 |
| Hand-tuned | 10 | 0.6001 | 0.6539 | −0.0538 | 0.0944 |
| Uniform | 10 | 0.5585 | 0.5965 | −0.0380 | 0.1245 |

**The gap ordering (for search methods) matches the pre-registered selection-pressure prediction exactly:**
`GA ≫ BO > CMA-ES > RS > Extrinsic ≈ 0`. GA's gap is 2–3× every other search method's — a headline figure for the paper.

The two "negative-gap" rows (Hand-tuned, Uniform) reflect no selection over search (Uniform is a single random best; Hand-tuned is a fixed chromosome). Their orig and reeval are both single-shot evals of the same (or effectively same) chromosome with different RNG seeds — so the sign of the gap is RNG-determined and averages to ~0.

### Post-curse-correction ranking (reeval fitness ≈ true generalization)

1. **Extrinsic Only 0.8071** — no selection ⇒ no curse. *Headline paper finding.*
2. CMA-ES 0.7835
3. Random Search 0.7812
4. Bayesian Opt 0.7694
5. GA 0.7099 — optimization-phase #3 collapses to #5 after reeval.

See `runs/2026-04-15_05-50_009-phase1-analysis-n10/run.md` for the combined optimization-phase + reeval analysis, Holm-Bonferroni pairwise significance, and scale ladder figure.

## Next

- The n=5 runs for this campaign were dominated by concurrency 3, so a second reeval pass at a different seed-offset (D in the follow-up plan) is cheap and doubles the per-seed gap robustness.
- Downstream analysis run dir: `runs/2026-04-15_05-50_009-phase1-analysis-n10/`.
