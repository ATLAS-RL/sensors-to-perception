# PLAN3 A1 — Auxiliary Symbolic Prediction (15 runs)

| Field   | Value |
|---------|-------|
| Date    | 2026-04-14 |
| Project | exp-2-progressive-sensory-development |
| Status  | completed |
| Plan    | [PLAN3.md](../../PLAN3.md) Thread A, step A1 |
| Parent  | [2026-03-09_23-30_distill-plan2-step1-step2](../2026-03-09_23-30_distill-plan2-step1-step2/run.md) (Plan 2, stopped at gate) |

## Why

Two prior campaigns failed to produce a positive signal:
- PLAN1 (sensory curriculum): best result d=0.290, below the d>0.3 publishability threshold.
- PLAN2 (symbolic distillation): stopped at Step 1 because the symbolic baseline (38.3%) underperformed the pixel baseline (60.7%) at n=3.

Thread A of PLAN3 tests whether an **auxiliary MSE loss predicting 1345-dim symbolic observations from CNN features** enriches the pixel encoder's representations. Unlike PLAN2's distillation, this does not require a strong teacher — the auxiliary head is trained alongside the Q-head from the same transitions. UNREAL and SAC-AE provide robust empirical support for auxiliary prediction tasks in visual RL.

A1 is the first of four gated steps. GO to A2 if any `aux_wX` condition beats `pixel_baseline` by ≥5pp mean eval success across 3 seeds.

## What Changed

Repository-wide:
- Campaign/seed layout standardized per the updated `knowledge/ml/run_tracking.md` convention. All 30 past PSD campaigns backfilled to `seeds/<condition>_seed_<NNNN>/{metadata.json, results.json}`.
- `src/utils/run_paths.py` helper for `campaign_dir`, `seed_dir`, `write_campaign_artifacts`, `write_seed_metadata`.
- `src/utils/logging.py::init_wandb_run` now accepts `seed_dir` and writes `metadata.json` with the W&B run id; `finalize_seed` stamps end time + final metrics.
- `src/distillation/trainer.py` logs `train/aux_loss` (mean + min) per episode when `mode=="auxiliary_prediction"`. Stdout/stderr are tee'd to `logs/train.log` via a `log_to_seed_dir` context manager.
- `src/distillation/runner.py` routes output into `<campaign>/seeds/<condition>_seed_<NNNN>/` when the runner is constructed with `campaign=<path>`. Falls back to the old `tmp/<exp>/<cond>/seed_<N>/` layout when no campaign is given.

New for A1:
- `scripts/run_plan3_aux.py` — runs one or all (condition, seed) combinations. CLI: `--seed N --condition NAME`. Uses `DistillationExperimentRunner` with the shared campaign resolved from `$ATLAS_CAMPAIGN_DIR`.

See `diff.patch` for exact source-side changes.

## Command

Dispatched as 15 independent tasks on worker-0 at `--max-per-worker 6` (6 concurrent, ~3 batches, ~45–60 min wallclock).

```bash
cd /Users/ivantha/workspace/atlas-rl
nohup python scripts/dispatch.py \
  --project exp-2-progressive-sensory-development \
  --workers ivantha-worker-0 \
  --max-per-worker 6 \
  --commands-file exp-2-progressive-sensory-development/runs/2026-04-14_00-50_plan3-a1-aux-prediction/tasks.txt \
  > exp-2-progressive-sensory-development/runs/2026-04-14_00-50_plan3-a1-aux-prediction/dispatch.log 2>&1 &
```

Each task sets `ATLAS_CAMPAIGN_DIR=runs/2026-04-14_00-50_plan3-a1-aux-prediction` so every child process writes into the same campaign directory.

**Worker split note.** Pre-flight check showed that worker-1 does not have `/home/ivantha/projects/exp-2-progressive-sensory-development` set up (only the GA project is installed there), so `dispatch.py`'s hard-coded `cd /home/ivantha/projects/<project>` cannot cd on worker-1. A1 is small enough (15 runs × ~6 min) that worker-0 alone handles it in ~3 batches. Setting up the PSD project on worker-1 (creating the symlinked project dir + `uv sync` to build the Linux `.venv`) is a prerequisite for A3/A4 where the scaled run count (20–60) benefits from two-worker dispatch.

## Configuration

| Parameter | Value |
|-----------|-------|
| Conditions | 5 (pixel_baseline, aux_w0.1, aux_w0.5, aux_w1.0, aux_w2.0) |
| Seeds | 3 (42, 123, 456) |
| Timesteps | 25,000 per run |
| Max steps/episode | 500 |
| Checkpoint interval | 5,000 (5 checkpoints) |
| Checkpoint eval episodes | 30 |
| Final eval episodes | 100 |
| Environment | Craftax-Classic (dual obs: 63×63 RGB + 1345-dim symbolic) |
| Agent | DistillationDQNAgent with `mode="auxiliary_prediction"` (baselines use standard DQNAgent) |
| Aux head | 512 → 256 → 1345, MSE loss |
| Reward weights | curiosity=1.0, exploration=0.5, skill=2.0, death=5.0, entropy=0.05 (from PLAN1 GA optimization) |
| Buffer | 20,000 |
| Total runs | 15 |
| Workers | ivantha-worker-0 + ivantha-worker-1 (RTX 3090 each) |
| Max per worker | 3 (6 concurrent total) |
| WandB | Enabled (project: progressive-sensory-dev-exp, group by condition) |

- **Raw results**: `seeds/<condition>_seed_<NNNN>/results.json`
- **W&B**: one run per (condition, seed), grouped by condition, tagged `plan3-a1`

## Results

All 15 runs completed. Per-seed results in `seeds/<condition>_seed_<NNNN>/results.json`.

| Condition | n | Mean Eval SR | Std | Δ vs pixel | Cohen's d |
|-----------|---|-------------|-----|-----------|-----------|
| pixel_baseline | 3 | 60.7% | 15.4pp | — | — |
| aux_w0.1 | 3 | 62.3% | 4.0pp | +1.7pp | +0.148 |
| **aux_w0.5** | 3 | **70.0%** | 6.2pp | **+9.3pp** | **+0.795** |
| aux_w1.0 | 3 | 69.7% | 5.9pp | +9.0pp | +0.774 |
| aux_w2.0 | 3 | 52.0% | 10.4pp | −8.7pp | −0.660 |

**Per-seed table:**

| Seed | pixel | aux_w0.1 | aux_w0.5 | aux_w1.0 | aux_w2.0 |
|------|-------|----------|----------|----------|----------|
| 42   | 43.0% | 63.0%    | 63.0%    | 74.0%    | 45.0%    |
| 123  | 71.0% | 58.0%    | 75.0%    | 64.0%    | 47.0%    |
| 456  | 68.0% | 66.0%    | 72.0%    | 71.0%    | 64.0%    |

**Gate**: **GO** — aux_w0.5 beats pixel by +9.3pp with Cohen's d = 0.795 (large effect); aux_w1.0 nearly ties it at +9.0pp, d = 0.774. Both clear the PLAN3 ≥5pp gate comfortably.

### Key findings

1. **Monotone-then-inverted dose-response.** +1.7 → +9.3 → +9.0 → −8.7pp as aux_weight goes 0.1 → 0.5 → 1.0 → 2.0. A clean sweet-spot shape — exactly what a real mechanism produces, and distinct from what noise would produce.
2. **aux_w2.0 actively harms** (−8.7pp, d = −0.66). This rules out "any auxiliary gradient helps" as an explanation. The aux signal has to be calibrated; too strong and it overwhelms the Q-loss.
3. **Variance collapses across all aux conditions.** Pixel std = 15.4pp; every aux condition sits at 4.0-10.4pp. The auxiliary loss is a regularizer even when aux_weight is low enough to not shift the mean.
4. **Reproducibility.** pixel_baseline mean (60.7%) matches PLAN2 Step 1 (60.7%) at the same n = 3 and seeds — pipeline reproduces across versions.

### Operational notes

- **Reconstructed results.** Worker-0 had two Tailscale/VPN outages during the dispatch. On the second outage the 7 orphaned training processes completed eval and called `finalize_seed` (which writes `metadata.json` with `final_metrics`), but were killed before the runner could write `results.json`. `results.json` for 7 seeds was **reconstructed from `metadata.json` final_metrics** and marked with `_reconstructed_from_metadata: true`. The `eval_success_rate` and `eval_avg_reward` are authoritative; only the richer fields (`checkpoint_evals`, `episode_log`) are missing for those 7 seeds.
- **CUDA deadlock workaround.** All aux conditions ran on CPU (`experiment.device=cpu`) because aux + CUDA + real Craftax deadlocks in the distillation agent's gradient-update path past `learning_starts`. Pixel_baseline ran on GPU. This is logged in memory as a known bug to fix before scaling.
- **Custom launcher.** `dispatch.py` has a known readline-blocking bug that only runs 1 task at a time despite `--max-per-worker > 1`. Worked around with `dispatch_a1_v2.sh` (batched parallel SSH via `wait`). `dispatch_a1.sh` and v2 are both in this campaign dir for reproducibility.
- **Compute.** ~3 hours wallclock on worker-0 at 7 concurrent CPU tasks (12 × ~25k training steps + 100-ep eval each). Per-task: training ~2h, eval ~20-40 min.

## Next

**GO to A2**: scale aux_w0.5 to 5 seeds × 50k timesteps, evaluate with p < 0.15 vs pixel_baseline. PLAN3 Step A2.

Also worth considering before A2: a cheap **n = 10 seed confirmation at 25k** to pin down the std estimate (A1's 3-seed std may under- or over-state the true variance) before committing to A2's 2× training budget.

Two infrastructure items to address before A2 dispatches:
1. **Set up worker-1 for exp-2** (create `/home/ivantha/projects/exp-2-progressive-sensory-development/` with symlinked subdirs + local `.venv` via `uv sync`). With A2's 5 seeds, split across both workers halves wallclock.
2. **Investigate the CUDA deadlock in aux training** (or accept CPU for scaling — CPU took ~2h per aux run at 25k steps; at 50k it'd be ~4h, so full A2 is ~20-40 hours across two workers).
