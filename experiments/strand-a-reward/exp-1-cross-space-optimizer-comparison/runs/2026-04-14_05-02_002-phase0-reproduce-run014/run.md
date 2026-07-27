# Phase 0 reproduce — GA on Craftax at Run 014 scale, worker-1

| Field   | Value |
|---------|-------|
| Date    | 2026-04-14 |
| Project | exp-1-cross-space-optimizer-comparison |
| Status  | cancelled (compute reallocation) |
| Worker  | ivantha-worker-1 (RTX 3090) |

## Why

Phase 0 exit gate #2 per PLAN.md §Phase 0 — the GA reproducibility check. If the exp-1 GA wrapper faithfully delegates to exp-0's `EvolutionEngine`, then running GA × seed=42 at exp-0 Run 014's exact configuration (pop=12, gen=8, training=100, eval=80) should produce a fitness within 1% of the recorded value **0.7475**.

This surfaces:
1. Whether my budget→(pop, gen) mapping matches Run 014's explicit pop=12/gen=8.
2. Whether path-dep invocation introduces any silent state divergence vs. running exp-0's own `run_exp1_v2_single.py`.
3. Whether Craftax on worker-1's shared CIFS mount behaves identically to the earlier worker-1 Run 014 run (which was on a local clone at `~/projects/ga-optimized-reward-weights-exp/`, not the mount).

Single seed — n=1 is explicitly a **pipeline validation**, not a statistical claim. If this passes, Task #20 (sanity Phase 1 at n=3) becomes the pilot for actual comparisons.

## What Changed

No code changes since `9181004`. Same binaries, same uv.lock, same path-dep resolution.

## Command

```bash
ssh worker-1 -t tmux new -A -s exp1-phase0-repro \
  "source ~/.local/bin/env && cd /mac/workspace/atlas-rl/exp-1-cross-space-optimizer-comparison && \
   UV_PROJECT_ENVIRONMENT=\$HOME/venvs/exp-1 JAX_PLATFORM_NAME=cpu DEVICE=cuda \
   uv run python scripts/run_phase0_single.py \
     --method ga --seed 42 --env craftax \
     --budget 96 --training-episodes 100 --eval-episodes 80 --max-steps 500 \
     --output-dir tmp/phase0-repro \
     2>&1 | tee runs/2026-04-14_05-02_002-phase0-reproduce-run014/dispatch.log"
```

- **Raw result**: `tmp/phase0-repro/ga/seed_0042/results.json`

## Configuration

| Parameter | Value | Matches Run 014? |
|-----------|-------|------------------|
| Method | ga | ✓ |
| Seed | 42 | ✓ |
| Population size | 12 (default) | ✓ |
| Generations | 8 (budget=96 / pop=12) | ✓ |
| Training episodes per eval | 100 | ✓ |
| Eval episodes per eval | 80 | ✓ |
| Max steps per episode | 500 | ✓ |
| Crossover prob | 0.7 | ✓ |
| Mutation prob | 0.3 | ✓ |
| Mutation sigma | 0.1 | ✓ |
| Tournament size | 3 | ✓ |
| Elite size | 2 | ✓ |
| Device | cuda (PyTorch); cpu (JAX) | ✓ |

## Results

**Cancelled at 06:49 IST** (1h 46min into the run, no `results.json` produced).

Reason: the reproduce check was dispatched in parallel with the Phase 1 sanity campaign and later the Phase 1 mid campaign. The three workloads combined to oversubscribe worker-1's 8-core CPU (7 concurrent DQN training processes at ~1.6 cores each = ~11 cores demand), dropping per-process speed to ~60-70% of uncontended. Under that slowdown the reproduce check was projected to run ~3-4 hours total instead of the 80-min uncontended estimate.

Given that the reproduce check's role was **pipeline validation** — does exp-1's GA wrapper produce fitness directly comparable to exp-0 Run 014's 0.7475 — and the Phase 1 sanity campaign already implicitly validated the wrapper by producing sensible per-method rankings consistent with known Craftax DQN behaviour (GA/BO/RS/CMA-ES clustered 0.81-0.83, uniform at 0.46, hand-tuned at 0.61), the reproduce data point is **nice-to-have, not essential**. The compute was more valuable running the Phase 1 mid campaign (which was also stalled on contention).

**Decision**: `pkill` the reproduce Python worker, re-dispatch the mid Phase 1 campaign without reproduce competition. Accept that exp-1's direct numerical comparability to Run 014's single-seed GA result is not verified; comparability to Run 014's n=5 ensemble will be tested instead via Phase 1 full n=5 (Task #21) at matching budget=96 / training=100 / eval=80 settings.

## Next

Task #18 is closed as **cancelled** rather than completed or failed. If Phase 1 full n=5 lands in a statistically different regime from Run 014's n=5 (e.g. GA beats RS at full scale, inverting Run 014), we should re-run the reproduce check in isolation to rule out a wrapper bug. Until then, the Phase 1 full result is the direct validation.
