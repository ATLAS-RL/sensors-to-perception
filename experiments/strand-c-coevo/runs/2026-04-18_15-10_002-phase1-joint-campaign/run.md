# Phase 1 joint-space campaign — worker-1

| Field   | Value |
|---------|-------|
| Date    | 2026-04-18 |
| Project | exp-5-reward-sensory-coevolution |
| Status  | submitted (relaunched via odysseus at 15:30 after scripts/dispatch.py retired) |
| Worker  | ivantha-worker-1 |
| Expected wall | ~18–23 h (down from ~46 h; worker-1 concurrency bumped 2 → 8) |
| Expected GPU-h | ~115 |

## Why

The scientific core of exp-5. Tests whether the exp-1 Phase 1 headline ("extrinsic-only wins after winner's-curse correction under fixed sensors") survives joint search over the 18-D reward × sensory space. Produces the evaluations required for:

- **H1 methodology stability** (winner's-curse ordering survives)
- **H2 compensation** (top-k configs have non-trivial schedules ≠ full_perception)
- **H3 interaction** (2-way ANOVA of reward × sensory on Phase 1 evals)
- **H5 curse of dimensionality** (CMA-ES closes the GA gap at 18-D with popsize=20)

## Scope

| Arm | N | Per-eval steps | Total evals |
|-----|---|----------------|-------------|
| 4 black-box (ga, random_search, bayesian_opt, cma_es) | 10 seeds × budget=150 | 50k | 6 000 |
| 3 fixed (extrinsic_only, uniform, hand_tuned) | 10 seeds × budget=1 | 50k | 30 |
| **Total** | — | — | **6 030** |

Seed list: `[42, 123, 456, 789, 1337, 2026, 7, 99, 314, 1618]` (matches exp-1 Phase 1).

## Configuration

| Parameter | Value |
|-----------|-------|
| Space | 18-D joint (`JointDesignSpace`) |
| Training episodes per eval | 100 |
| Eval episodes per eval | 80 |
| Max steps per episode | 500 |
| Device | cuda (RTX 3090, 24 GB free on start) |
| Concurrency | 8 per worker-1 (16 CPU threads = 8 × OMP_NUM_THREADS=2) |
| Budget (black-box) | 150 |
| GA pop / CMA popsize | 20 / 20 |
| Optuna n_startup_trials | 10 |
| WandB project | exp-5-reward-sensory-coevolution |

## Command

Initial launch (retired): `python ../scripts/dispatch.py ... --max-concurrent 2`. Killed at 15:30 (0/70 completed, ~1h lost) when `scripts/dispatch.py` was retired in favor of odysseus.

Relaunch (current, via odysseus persistent queue):
```bash
bash scripts/enqueue_phase1.sh
# enqueues 70 tasks (7 methods × 10 seeds) to the odysseus daemon; each task
# prefixes OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 so
# 8 concurrent × 2 threads = 16 threads = exactly worker-1's core count.

# Config: ~/.odysseus/config.yaml now has worker-1 max_per_worker=8 and
# exp-5 default_exclude_workers: [ivantha-worker-0].
```

Monitor live state via:
- `odysseus status` (CLI)
- http://mac.local:8787 (dashboard)
- https://wandb.ai/ivantha/exp-5-reward-sensory-coevolution (training curves)

## Monitoring

Every ~12 GPU-h (8 wall-h at 2× conc.):

```bash
# Mid-campaign status (local on Mac after rsync from worker-1)
rsync -a ivantha-worker-1:/home/ivantha/projects/exp-5-reward-sensory-coevolution/tmp/ tmp/
uv run python scripts/phase1_status.py --results-dir tmp/phase1

# WandB dashboard
# https://wandb.ai/ivantha/exp-5-reward-sensory-coevolution
```

## Results

**Completed 2026-04-20.** 70/70 `results.json` on disk, all 7 methods × 10 seeds.

Pre-reeval leaderboard (from `analyze_phase1.py`, see `tmp/phase1-analysis/`):

| Rank | Method | Mean | Std | 95% CI |
|-----:|--------|-----:|----:|--------|
| 1 | Bayesian Opt (TPE) | 0.8223 | 0.0025 | [0.8208, 0.8238] |
| 2 | GA | 0.8221 | 0.0014 | [0.8213, 0.8230] |
| 3 | CMA-ES | 0.8220 | 0.0016 | [0.8211, 0.8229] |
| 4 | Random Search | 0.8210 | 0.0018 | [0.8199, 0.8220] |
| 5 | Extrinsic Only | 0.8072 | 0.0236 | [0.7922, 0.8198] |
| 6 | Uniform | 0.6579 | 0.0955 | [0.5994, 0.7114] |
| 7 | Hand-tuned | 0.6306 | 0.1514 | [0.5329, 0.7077] |

- 4 black-box optimizers cluster tightly at ~0.822; pairwise Holm p > 0.88 (indistinguishable pre-reeval).
- Extrinsic Only meaningfully behind (Hedges' g ~0.85 vs each black-box), Holm p ≈ 0.82.
- Top-5 configs: 4 BO + 1 GA. All have non-trivial reward weights ≠ extrinsic-only.
- Top-1: BO/seed=2026 fitness=0.8264 with reward_genes first-5 = [0.046, 0.003, 0.97, 0.223, 0.478].

## Execution notes (operational)

- **Duration:** 2026-04-18 15:10 → 2026-04-20 ~00:00 (~33 h wall).
- **Admission-bug churn:** Pre-fix odysseus daemon restarts emptied `self.running`, causing over-admission bursts up to 16 concurrent on worker-1 vs configured `max_per_worker`. Manually killed excess procs every 60-90 min when RAM dropped <5G. Fixed once the new 3-process architecture was deployed (supervisor sidecars rebuilding `self.running` each tick); from that point, admission respected `max_per_worker=4`.
- **Memory-leak pattern (unresolved):** black-box tasks (GA/RS/BO/CMA-ES) grow from ~3GB → 10-11GB RSS over ~80 min, past their expected ~5GB replay-buffer ceiling. Likely the WandB Go-client leak pattern documented in MEMORY.md, though we ran without `--wandb` flag. Working mitigation was the kill-2-newest-when-RAM<5G rhythm; net cost ~30% more retries.
- **Retries:** 101 failed-task YAMLs accumulated across attempts (many duplicates from early enqueue chaos). The 70 unique (method, seed) combos all landed cleanly by end-of-campaign.

## Next

- P1.4 **DONE** — `scripts/analyze_phase1.py` produced `tmp/phase1-analysis/{analysis.md, results_table.md, anytime.png, best_x_top5.json, pairwise.json, summary.json}`.
- **P2 (Winner's-curse reeval)**: 4 black-box methods × 10 seeds × 2 offsets (+10000, +20000) = 80 reeval tasks. Enqueueing now. Expected ~12-15 h wall at 4-wide on worker-1.
- **P3 (Factorial + ANOVA)** after P2 completes.

## 2026-04-19 — Resume on improved odysseus

The daemon init bug is fixed. Dropped my feeder workaround (scripts/feeder.sh) — unnecessary now. Pending staged tasks moved back to `queue/queued/`, daemon resumed, admitting 6 concurrent on worker-1 per config `max_per_worker: 6`. Protocol stays at budget=80 / training-episodes=50.

## 2026-04-20 — Phase 1 done; Phase 2 dispatched

70/70 results landed. Analysis written. See above for leaderboard. Dispatched Phase 2 reeval (80 tasks, both offsets).
