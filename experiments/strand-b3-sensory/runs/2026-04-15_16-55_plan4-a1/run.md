# PLAN4 A1 — Progressive sensory curriculum (hedged)

| Field   | Value |
|---------|-------|
| Date    | 2026-04-15 |
| Project | exp-2-progressive-sensory-development |
| Status  | pending-dispatch |
| Plan    | `../../PLAN4.md` |
| Predecessors | Plan 1 null (n=30), Plan 2 aborted (n=3), Plan 3 null (pooled n=14) |

## Why

Plans 1–3 all failed to find a publishable signal for training-time sensory
scaffolding of pixel DQNs on Craftax. Plan 4 hedges: one mechanism
(`progwd_abs10k`) that uses symbolic input as a direct, fading signal to the
policy (never tested properly — Plan 2 aborted at n=3), and one that revisits
Plan 1's pixel-only curriculum but with an **absolute-step** schedule so the
curriculum is not confounded with epsilon-decay / buffer-turnover timing.

## What Changed

Code (relative to the plan-3 commit):

- `src/distillation/agent.py` — added `withdrawal_horizon_steps: Optional[int] = None` to `DistillationConfig`. `_get_withdrawal_weight()` uses it as the denominator when set; falls back to `total_timesteps` otherwise. Preserves the existing relative schedule behaviour.
- `src/distillation/trainer.py` — routes `mode="pixel_resolution_curriculum"` to the new `ResolutionCurriculumWrapper`. Calls `env.set_step(global_step)` after each env step when the env supports it. Per-episode WandB logs `curriculum/withdrawal_weight` (progwd) and `curriculum/current_px` (pixcur).
- `src/environments/resolution_curriculum_wrapper.py` — new. Wraps the pixel Craftax env with step-scheduled downsample + upsample (linear px schedule, absolute step horizon, clipped beyond).
- `configs/experiment/distillation.yaml` — new fields: `withdrawal_horizon_steps`, `resolution_{schedule,start_px,end_px,horizon_steps}`.
- `scripts/run_plan4.py` — new entrypoint. 3 conditions, seeds `10001..10005`.

## Command

```bash
# From the exp-2 project dir on the Mac
cd /Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development
nohup ./runs/2026-04-15_16-55_plan4-a1/dispatch.sh \
  > runs/2026-04-15_16-55_plan4-a1/task-logs/_nohup.log 2>&1 &
```

Dispatcher: `dispatch.sh` (portable bash 3.2, remote `pgrep` throttle at
`MAX_REMOTE=5`). The `exec >>` redirect at its top captures every echo to
`task-logs/_dispatch.log` so the log is authoritative for what launched.

## Configuration

| Parameter | Value |
|-----------|-------|
| Conditions | 3 (`pixel_baseline`, `progwd_abs10k`, `pixcur_abs10k`) |
| Seeds | 5 × `10001, 10002, 10003, 10004, 10005` |
| Timesteps | 25_000 per run |
| Max steps/episode | 500 |
| Checkpoint interval | 5_000 |
| Final eval episodes | 100 |
| Environment | Craftax-Classic (modes: pixel / dual / resolution-curriculum) |
| `progwd_abs10k` | symbolic weight 1.0 → 0.0 linear over steps 0 → 10k |
| `pixcur_abs10k` | effective px 16 → 63 linear over steps 0 → 10k (AREA ↓, NEAREST ↑) |
| Device | CPU |
| Worker | ivantha-worker-0 (60 GB RAM) |
| Max parallel (remote) | 5 |
| Total runs | 15 |
| WandB | project `progressive-sensory-dev-exp`, tagged `plan4-a1` |

## Results

All 15 runs completed.

### Per-condition means

| condition | n | mean | σ |
|---|---|---|---|
| pixel_baseline | 5 | 57.00% | 14.85 |
| progwd_abs10k | 5 | **65.40%** | 18.47 |
| pixcur_abs10k | 5 | 50.60% | 10.78 |

### Paired Δ per seed

| seed | pixel | progwd | pixcur | Δ(progwd) | Δ(pixcur) |
|---|---|---|---|---|---|
| 10001 | 47.0 | 57.0 | 41.0 | +10.0 | −6.0 |
| 10002 | 71.0 | 72.0 | 59.0 | +1.0 | −12.0 |
| 10003 | 36.0 | 91.0 | 56.0 | **+55.0** | +20.0 |
| 10004 | 65.0 | 66.0 | 60.0 | +1.0 | −5.0 |
| 10005 | 66.0 | 41.0 | 37.0 | **−25.0** | −29.0 |

### Pooled (paired n=5)

| contrast | Δ̄ | σ(Δ) | Cohen's d_z | paired t | wins | Wilson 95% CI wins |
|---|---|---|---|---|---|---|
| progwd − pixel | **+8.40pp** | 29.15 | **+0.29** | +0.64 | 4/5 | [0.38, 0.96] |
| pixcur − pixel | −6.40pp | 17.62 | −0.36 | −0.81 | 1/5 | [0.04, 0.62] |
| progwd − pixcur | **+14.80pp** | 12.32 | **+1.20** | **+2.69** | 5/5 | [0.57, 1.00] |

**Gate outcome**:

- `pixcur_abs10k`: **STOP**. Negative mean, 1/5 wins. Plan 1's null holds under absolute schedule — dropping pixel-only resolution curriculum from further plans.
- `progwd_abs10k`: **MARGINAL**. Δ̄ passes +5pp (+8.40), but d_z=0.29 just misses the >0.3 threshold and Wilson CI on wins crosses 0.5. Floor-lifting pattern recurs (seed 10003 at +55pp drives most of the mean).
- `progwd − pixcur` head-to-head is very strong (5/5 wins, d_z=1.20, t=2.69) — regardless of the pixel-vs-progwd gate, progwd strictly dominates the pixel curriculum.

**Decision**: extend progwd + pixel to n=10 (A2, seeds 10006–10010). The mean passes the threshold, 4/5 wins is promising, and the head-to-head effect is unambiguous. A2 will reveal whether this is a true signal or a Plan 3–style winner's-curse that collapses with more seeds.

## Next

- **A2 campaign**: `../2026-04-15_23-10_plan4-a2-progwd-extend/` — 2 conditions × 5 new seeds = 10 runs. Launched 2026-04-15 23:11.
- Re-gate at pooled n=10 (strict three-criterion test).
- If pass → A3 at 100k steps on winner + pixel (publication-grade).
- If fail → record progwd as an n=5 sighting with floor-lifting pattern; thesis reframes to "training-time symbolic scaffolding is a regularizer, not a ceiling-raiser" with plans 3 + 4 as joint evidence.
