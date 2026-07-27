# PLAN3 A1 — n=10 confirmation at 25k

| Field   | Value |
|---------|-------|
| Date    | 2026-04-14 |
| Project | exp-2-progressive-sensory-development |
| Status  | submitted |
| Parent  | [2026-04-14_00-50_plan3-a1-aux-prediction](../2026-04-14_00-50_plan3-a1-aux-prediction/run.md) (original A1, n=3, GO verdict) |
| Plan    | [PLAN3.md](../../PLAN3.md) Thread A, step A1 — seed-scaling confirmation |

## Why

A1's 3-seed result was **statistically fragile**. Pixel_baseline std was 15.4pp, aux stds 4.0–10.4pp, and the gate passed at +9.3pp (d=0.795). But n=3 gives a wide std estimate: the true pixel std could be anywhere from ~7 to ~30pp. If it's closer to the upper end, the effect size shrinks materially.

Before committing compute to A2 (5 seeds × 50k) or A3 (10 seeds × 100k), cheaply confirm A1's effect survives at n=10. Ground rule: **if the +9pp gap or d>0.3 vanishes at n=10, don't spend A3's budget.**

Focuses only on the three conditions that matter for the decision:

- `pixel_baseline` — need tighter std estimate (most likely source of noise in A1)
- `aux_w0.5` — winner in A1 (+9.3pp, d=0.795)
- `aux_w1.0` — near-tied in A1 (+9.0pp, d=0.774); pick between 0.5 and 1.0 as A3 target

Omitted: aux_w0.1 (too weak, d=0.148), aux_w2.0 (actively harms, d=-0.66). Decisions already made there.

## What Changed

Only trainer change:
- `src/distillation/trainer.py`: added `torch.backends.cudnn.benchmark = False` at module scope. Fixes the aux-CUDA deadlock that blocked scaling past `learning_starts=1000` in A1. Verified — 1500-step and 3000-step runs complete on GPU without hanging. Per-step speed on GPU with this mitigation is ~8 it/s (vs ~5 it/s on CPU) — the cudnn kernel selection was the only hang, not the speed ceiling. The deeper bottleneck is elsewhere (JAX-CPU env step + dual-obs numpy→tensor in the training loop) and is tracked separately.

Reused as-is:
- `scripts/run_plan3_aux.py` (already accepts `--seed` and `--condition` for per-task dispatch).
- `scripts/analyze_plan3_a1.py` with `--campaign` arg points at this new campaign.

Seeds:
- Original A1 used 42, 123, 456.
- This campaign adds 7 new seeds: **789, 1337, 2024, 3141, 4242, 5678, 9999** (PLAN3 spec).
- Combined analysis (A1 ∪ this campaign) gives n=10 per condition.

## Command

Dispatched on worker-0 with the custom parallel-ssh launcher (`dispatch_a1_v2.sh` pattern proven in A1 — avoids `dispatch.py`'s known readline-blocking bug). `max_parallel=4` to fit in 60 GB RAM at ~7 GB/process.

Tasks: 3 conditions × 7 seeds = 21 runs. Expected wallclock: ~11 h on CPU at 4-concurrent (25 k steps × ~2 h/run / 4 batches). Dispatched on CPU because the cudnn.benchmark=False mitigation unlocks GPU correctness but doesn't deliver a meaningful speedup here (8 vs 5 it/s).

```bash
cd /Users/ivantha/workspace/atlas-rl
( nohup bash exp-2-progressive-sensory-development/runs/2026-04-14_22-15_plan3-a1-n10-confirm/dispatch_n10.sh \
    >> exp-2-progressive-sensory-development/runs/2026-04-14_22-15_plan3-a1-n10-confirm/dispatch.log 2>&1 \
    < /dev/null & echo $! > /tmp/n10_dispatch.pid )
```

## Configuration

| Parameter | Value |
|-----------|-------|
| Conditions | 3 (pixel_baseline, aux_w0.5, aux_w1.0) |
| Seeds (this campaign) | 7 (789, 1337, 2024, 3141, 4242, 5678, 9999) |
| Combined with A1 for n=10 | 10 (42, 123, 456, 789, 1337, 2024, 3141, 4242, 5678, 9999) |
| Timesteps | 25,000 per run |
| Max steps/episode | 500 |
| Checkpoint interval | 5,000 |
| Final eval episodes | 100 |
| Environment | Craftax-Classic (dual obs: 63×63 RGB + 1345-dim symbolic) |
| Agent | DistillationDQNAgent, aux head Linear(512,256)→Linear(256,1345) |
| Device | CPU (aux+CUDA deadlock mitigated via cudnn.benchmark=False but perf parity with CPU; prefer proven CPU path) |
| Workers | ivantha-worker-0 (16-core Ryzen 9 9950X, 60 GB RAM) |
| Max parallel | 4 |
| Total runs | 21 |
| WandB | Enabled (project: progressive-sensory-dev-exp, tagged plan3-a1-n10) |

## Results

_To fill in after all 21 tasks complete._

### Pooled analysis (A1 + n10, total n=10 per condition)

| Condition | n | Mean Eval SR | Std | Diff vs pixel | Cohen's d | Publishable? |
|-----------|---|-------------|-----|---------------|-----------|--------------|
| pixel_baseline | 10 | — | — | — | — | baseline |
| aux_w0.5 | 10 | — | — | — | — | — |
| aux_w1.0 | 10 | — | — | — | — | — |

**Gate**: GO to A3 if best aux still beats pixel by ≥5pp with d>0.3 at n=10. Otherwise reconsider.

## Next

_TBD after gate decision._
- **GO**: A3 (10 seeds × 100k, winner vs pixel_baseline) for the publication-grade result.
- **STOP/INVESTIGATE**: the A1 effect didn't survive at n=10 — investigate before committing more compute.
