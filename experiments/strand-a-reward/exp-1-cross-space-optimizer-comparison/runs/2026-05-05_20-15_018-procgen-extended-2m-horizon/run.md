# Phase 3 Procgen — extended-horizon rerun (2M timesteps, n=5, worker-1)

| Field   | Value |
|---------|-------|
| Date    | 2026-05-05 → 2026-05-06 |
| Project | exp-1-cross-space-optimizer-comparison |
| Status  | done (25/25, 0 failures) |

## Why

Phase 3 of the [`drop-or-fix-the-velvet-coral`](~/.claude/plans/drop-or-fix-the-velvet-coral.md) plan: refresh the §5 Procgen panel of the AutoML 2026 winner's-curse paper at `papers/02-main-winners-curse-methodology/2026-05-14_automl-2026/`. The original 100-episode Procgen run (`runs/2026-05-03_16-23_016-phase3-cross-substrate-minatar-procgen/`) returned a floor-bounded null: all five 95% CIs collapsed to 0.300 (random-policy / no-coin-found rate). The reviewer-facing weakness was "your protocol does not work on Procgen"; the budget gap was the real cause (Phase 1 search trained at 5×10⁶ env steps; the cross-substrate retrain trained at 100 episodes ≈ 50K env steps, two orders of magnitude below the search budget).

This rerun uses **2,000,000 environment timesteps per cell** (40× the original budget) on the same five sensory-schedule chromosomes, to either:
- escape the floor and report a corrected ranking (paper-positive), or
- strengthen the floor-bound at 40× horizon (also paper-positive: a stronger boundary finding).

Outcome: **escape**. Mean fitness 0.545–0.585, all CIs above the 0.300 floor; cluster ordering inverts on the search-method side relative to Crafter.

## What changed

Code (committed earlier in this branch):

- `scripts/crossenv_single.py` — `--training-timesteps INT` argument, gated to `--target-env procgen_coinrun`. Auto-bumps the effective episode budget so the trainer's outer loop can host the timestep budget; budget provenance is recorded in `results.json` (`training_episodes_requested`, `training_timesteps_requested`, `training_episodes_effective`).
- `exp1/evaluation/procgen_sensory.py` — `training_timesteps` plumbed through `__init__` and `__call__` to `evaluate_chromosome`. The `StepCountingDevelopmentalWrapper.total_steps` reads from `training_timesteps` when set, so the curriculum progress variable `p` runs over the timestep budget rather than the episode-count proxy.
- `exp-0-ga-optimized-reward-weights/src/training/trainer.py` (cross-repo) — `Trainer.train()` accepts `max_total_steps`; `evaluate_chromosome` accepts `training_timesteps` and forwards it. Backwards-compatible: existing 7 callers using episode-only budgets are unchanged.
- `scripts/enqueue_phase3_procgen_extended.sh` — bash dispatch, worker-1-pinned, with `smoke` (2 cells) / `full` (25 cells) modes.

## Command

```bash
# Phase 1 — 2-cell smoke (extrinsic_only seed 1, ga seed 1) at 2M timesteps
bash scripts/enqueue_phase3_procgen_extended.sh smoke
# → runs/2026-05-05_18-26_017-procgen-extended-smoke-2m/

# Phase 2 — full 25-cell campaign (5 methods × 5 seeds)
bash scripts/enqueue_phase3_procgen_extended.sh full
# → this dir
```

Per-cell command (after odysseus admission, on worker-1):
```
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  uv run --frozen --extra procgen python scripts/crossenv_single.py \
    --results-json tmp/phase2/<method>/seed_<src>/results.json \
    --target-env procgen_coinrun --seed <seed> \
    --training-timesteps 2000000 --training-episodes 100 \
    --eval-episodes 80 --max-steps 500 --device cuda \
    --output-dir runs/2026-05-05_20-15_018-procgen-extended-2m-horizon/seeds/procgen_coinrun_<method>_seed_<seed>
```

## Outcome

**25/25 cells succeeded; 0 failures.** Mean fitness range 0.545–0.585. All five per-method 95% bootstrap CIs lie strictly above the 0.300 random-policy floor.

Per-method (n=5, stratified paired bootstrap CI, ranked):

| Method            | Mean   | 95% CI            |
|-------------------|--------|-------------------|
| Random search     | 0.585  | [0.558, 0.612]    |
| BO-TPE            | 0.569  | [0.539, 0.597]    |
| CMA-ES            | 0.560  | [0.510, 0.624]    |
| Genetic algorithm | 0.547  | [0.520, 0.577]    |
| Extrinsic-only    | 0.545  | [0.524, 0.574]    |

**Cross-substrate finding.** Random search retains the lead it holds on Crafter (0.813 [0.811, 0.817] there). Extrinsic-only inverts from second on Crafter (0.810 [0.805, 0.814]) to last on Procgen-Coinrun. The corrected-ranking direction is therefore not transitive across the two pixel-RL substrates within the same sensory-schedule design space — substrate-conditional inversion lands on the search-method side rather than the baseline side.

The aggregated CIs landed in `papers/02-main-winners-curse-methodology/2026-05-14_automl-2026/figures/exp6_wc_cross_substrate_cis.csv` via `PROCGEN_CAMPAIGN=2026-05-05_20-15_018-procgen-extended-2m-horizon python scripts/cross_substrate_cis.py`. Paper §5 + Table 5 + abstract + §1 contributions + limitations + appendix updated in commit `aef361b` of `ATLAS-RL/papers`.

## Operational notes (lessons learned)

The first dispatch attempt at `max_per_worker=4` cascaded: each DDQN cell's replay buffer grows monotonically, so 4-concurrent at 2M timesteps eventually pushed peak RAM past 46 GiB. OOM-killer triggered SIGKILLs on 18 cells; SSH-launch handshakes timed out at 60 s once load avg climbed to ~89; 18 zombie crossenv processes persisted on worker-1 even after odysseus had marked the tasks FAILED.

Recovery sequence (recorded in `~/.claude/projects/-Users-ivantha-workspace-atlas-rl/memory/odysseus_concurrency_lessons.md`):

1. `pkill -9 -u ivantha -f crossenv_single.py` on worker-1 (kills self-SSH session as a side effect; expected).
2. `~/.odysseus/config.yaml` worker-1 `max_per_worker: 4 → 1`. **SIGHUP did not pick up the change** — daemon's `reload_config()` only diffs worker add/remove, not field edits. Required full `launchctl unload && launchctl load` of `com.ivantha.odysseus.plist`. exp-7's running task on worker-0 survived the bounce per design.
3. `requeue-campaign --failed-only` did NOT reset the `attempts` counter; the requeued tasks immediately re-failed at `attempts=4 ≥ 3`. Cancelled the queued tasks and re-enqueued fresh (new task IDs, attempts=0).
4. First re-enqueue: `for x in $list; do …` in zsh silently failed to word-split (zsh treats unquoted parameter expansions as single values). Produced 4 broken tasks with `--seed "1 4 5"` instead of three iterations. Wrap in `bash -c '...'`.
5. Second re-enqueue: `declare -A` failed silently on Mac's bash 3.2.57 (frozen at GPL2 due to GPL3 licensing). Produced 20 broken tasks with garbled seed/src args. Switched to parallel indexed arrays.
6. Third re-enqueue (parallel arrays + bash explicit): 18 tasks queued cleanly.
7. Mid-campaign (after 4 retry3 cells DONE), bumped `max_per_worker: 1 → 2` and bounced daemon. RAM peaked at ~28 GiB (well under 46 GiB ceiling); GPU utilisation rose 47% → 87%; throughput halved per-cell wall.

Final per-cell wall at `max_per_worker=2`: ~1 hr/cell. Retry3 drained 18 cells in ~16 hours wall (started 23:32 on 2026-05-05; final completion 21:25 on 2026-05-06). No failures across the second batch.

The two memory entries pre-recorded for next time:
- [`odysseus_concurrency_lessons.md`](~/.claude/projects/-Users-ivantha-workspace-atlas-rl/memory/odysseus_concurrency_lessons.md) — DDQN replay-buffer RAM growth, SIGHUP limits, requeue counter, orphan-process cleanup.
- [`mac_bash_compat.md`](~/.claude/projects/-Users-ivantha-workspace-atlas-rl/memory/mac_bash_compat.md) — zsh word-split, bash 3.2 missing `declare -A`, parallel-arrays template.
