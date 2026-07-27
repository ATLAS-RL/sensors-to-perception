# Exp1 v2 — Resume on Worker-1

| Field   | Value |
|---------|-------|
| Date    | 2026-03-09 |
| Project | ga-optimized-reward-weights-exp |
| Status  | complete |
| Parent  | 013-exp1v2-stopped-partial |

## Why

Resume the exp1_v2 experiment to complete all remaining methods. Previous runs (011-013) completed GA (5/5) and RS (3/5) on worker-0 using Ray. This run uses SSH dispatch to worker-1 with WandB enabled for proper logging.

Remaining work: RS (2 seeds: 789, 1337), BO (5 seeds), Hand-tuned (5 seeds), Uniform (5 seeds), Extrinsic-only (5 seeds) = 22 evaluations total.

## What Changed

- Created `scripts/run_exp1_v2.py` (non-archived, Ray-free version with WandB)
- Created `scripts/run_exp1_v2_single.py` for per-(method, seed) parallel dispatch
  - Each invocation handles one method+seed combination independently
  - Enables 6 concurrent evaluations on worker-1
- Set up worker-1 project directory with SMB symlinks + local .venv
- Configured WandB auth on worker-1

## Command

```bash
cd /Users/ivantha/workspace/atlas-rl
nohup python scripts/dispatch.py \
  --project ga-optimized-reward-weights-exp \
  --workers ivantha-worker-1 \
  --max-per-worker 6 \
  --commands-file ga-optimized-reward-weights-exp/runs/2026-03-09_16-55_014-exp1v2-resume-worker1/tasks.txt \
  > ga-optimized-reward-weights-exp/runs/2026-03-09_16-55_014-exp1v2-resume-worker1/dispatch.log 2>&1 &
```

22 tasks dispatched in batch mode (6 concurrent on worker-1).

## Configuration

| Parameter | Value |
|-----------|-------|
| Conditions | 6 (GA, Random Search, Bayesian Opt, Hand-tuned, Uniform, Extrinsic-only) |
| Seeds | 5 [42, 123, 456, 789, 1337] |
| Episodes per eval | 100 (~50k steps) |
| Eval episodes | 80 |
| Max steps/episode | 500 |
| GA config | pop=12, elite=2, gen=8, cx=0.7, mut=0.3, sigma=0.1 |
| RS/BO evaluations | 92 |
| Worker | ivantha-worker-1 (RTX 3090, 8C/16T, 48 GB RAM) |
| Max per worker | 6 (concurrent evals, ~3.3 GB VRAM, ~12 GB RAM) |
| WandB | Enabled (project: ga-reward-weights-exp) |
| Dispatch | SSH batch via dispatch.py (22 tasks, 6 concurrent) |

## Completed (from previous runs)

| Method | Seeds Completed |
|--------|----------------|
| GA | 5/5 (42, 123, 456, 789, 1337) |
| Random Search | 3/5 (42, 123, 456) |

## Results

### Completion: 30/30 (6 methods x 5 seeds)

All tasks completed 2026-03-10 ~08:00 IST.

### Method Rankings

| Rank | Method | Mean Fitness | Std | Mean SR | Mean Eff | Hedges' g vs GA |
|------|--------|-------------|-----|---------|----------|-----------------|
| 1 | **Bayesian Opt** | **0.8232** | 0.003 | 1.000 | 0.893 | -3.46 |
| 2 | **Extrinsic Only** | **0.8151** | 0.008 | 0.988 | 0.879 | -2.96 |
| 3 | **Random Search** | **0.8099** | 0.012 | 0.973 | 0.887 | -2.59 |
| 4 | GA | 0.7500 | 0.027 | 0.835 | 0.878 | — |
| 5 | Hand-Tuned | 0.6433 | 0.130 | 0.585 | 0.863 | +1.03 |
| 6 | Uniform | 0.6152 | 0.082 | 0.518 | 0.861 | +1.99 |

### Hypothesis Verdicts

| Hypothesis | Verdict |
|------------|---------|
| H1: GA > RS (p < 0.05) | **Rejected — REVERSED.** RS > GA, g = -2.59, p = 0.016 uncorrected |
| H2: GA > BO (p < 0.05) | **Rejected — REVERSED.** BO > GA, g = -3.46, p = 0.008 uncorrected |
| H3: GA > Hand-tuned (p < 0.05) | **Not supported.** p = 0.21, hand-tuned variance too high |
| H4: All optimizers > baselines | **Partial.** BO > Extrinsic-only; but GA < Extrinsic-only |
| H5: GA lower variance than RS | **Rejected — REVERSED.** GA std 2.2x higher than RS |

Note: With n=5 per group and 15 pairwise comparisons, no test survives Holm-Bonferroni correction (minimum achievable p = 0.0079 > corrected threshold 0.0033). Effect sizes are reported as the primary evidence.

### Key Findings

1. **BO is the best optimizer** — 100% SR on all 5 seeds, std = 0.003. Consistently drives curiosity → 0.
2. **Extrinsic-only at #2** — zero intrinsic rewards (0.815) beats GA (0.750) with complete rank separation (Cliff's delta = -1.0). Challenges whether intrinsic rewards help at this training scale.
3. **GA overfitting** — mean internal fitness 0.813 drops to 0.750 on re-evaluation (gap = -0.063). Selection pressure amplifies noise from stochastic RL training.
4. **Weight consensus** — all optimization methods agree: high death_penalty (5-6), moderate skill_completion (2-3), low curiosity (~0), low entropy (~0.04).
5. **Success rate is the bottleneck** — efficiency and reward components are similar across methods; the 0.4 × SR component drives 83% of the GA-vs-BO fitness gap.

### Operational Notes

- SMB mount on worker-1 has uid=0 (root), preventing writes. Results saved to `local_tmp/` on worker and SCP'd to Mac.
- dispatch.py's blocking `readline()` in `drain_output()` caused task queue stalls when long-running tasks held SSH connections. Fixed by dispatching remaining short tasks in a separate dispatch process.
- Total GPU time: ~20 hours on worker-1 RTX 3090 (6 concurrent for optimization methods, sequential for fixed baselines).

## Next

1. Run `scripts/analyze_results.py` for publication-quality figures and full statistical tables
2. Proceed to Exp 7 (Fitness Function Ablation) per PLAN.md execution order
3. Investigate GA overfitting: consider multi-evaluation averaging per chromosome
4. Consider whether the extrinsic-only finding changes the scope of remaining experiments

---

## Addendum 2026-07-12: method-asymmetric re-evaluation (audit F4)

**Provenance.** Run 014's results stand as recorded; this note corrects their
interpretation. Until the 2026-07-12 commit, `src/training/runner.py` re-evaluated the
GA's best chromosome fresh (line ~305) while RS and BO stored their in-search maxima
(lines ~445/~571). The GA's reported best_fitness therefore already paid the winner's
curse once while RS/BO's did not, so this run's internal GA-vs-RS-vs-BO ordering (BO #1,
RS #3, GA #4) mixes corrected and uncorrected quantities and is NOT a like-for-like
ranking. The run.md's own note (L95, "GA overfitting... gap = −0.063") observed the
symptom. The asymmetry does not affect exp-1's Run-014 reproduction, which re-evaluated
every method under the paired-offset protocol; that is the ranking the thesis reports.
The runner now re-evaluates the best candidate for RS and BO symmetrically (future runs
only; this campaign was not re-run). In-search maxima remain recoverable from
all_fitnesses.
