# exp-3-foveated-vision — Learning Where to Look in Craftax

## Context

**Why this exists.** The thesis title is *"From Sensors to Perception: Evolving Open-World Game Agents with Reinforcement Learning."* Part 1 (exp-0/exp-1) covers intrinsic-reward optimization and, via the exp-1 winner's-curse result, delivers a methodological contribution. Part 2 (exp-2) covers developmental sensory degradation — "sensors." Neither project delivers the **perception** half of the title: *learned, task-driven attention over sensors*. exp-3 fills that gap.

**What this experiment adds.**
1. A foveated-vision observation wrapper for Craftax with a learned discrete gaze head (9×9 = 81 tiles).
2. A gaze-policy comparison (**fixed-center vs random vs learned**) establishing that learned gaze helps.
3. Bayesian Optimization (TPE) over a 4-D fovea hyperparameter space, reusing exp-1's optimizer stack.
4. exp-1-style **winner's-curse-corrected evaluation** (paired offset reeval at h=100 & h=200) on the top-5 candidates — the direct methodological link from exp-3 back to exp-1.

**Scope (user decision).** Tier 1+2: Phases 0-3, BO-only (no CMA-ES), ~90 wall-hours on worker-1. AutoML-Conf / RLC main-track bar.

**Device policy (user decision).** GPU-first with CPU fallback. 5k-step CUDA smoke of the gaze-augmented agent; if it deadlocks (exp-2 precedent with aux+CUDA+Craftax), fall back to CPU.

**Entropy regularization (user decision).** Off by default. If gaze collapse is observed (`gaze_entropy → 0` in WandB), add β=0.01 and note it as an ablation.

---

## Repository structure

Create `/Users/ivantha/workspace/atlas-rl/exp-3-foveated-vision/` mirroring exp-2's top-level layout. Files marked **[copy]** come verbatim from exp-2/exp-1; **[new]** require writing; **[edit]** are copied then modified at specific lines.

### Top-level
- `pyproject.toml` **[edit from exp-2]** — name → `exp-3-foveated-vision`; add `cma>=3.3.0` and `optuna>=3.3.0` deps.
- `README.md`, `AGENTS.md`, `PLAN.md` **[new]** — mirror exp-2's structure; `PLAN.md` = this plan.
- `.gitignore` **[copy from exp-2]**.
- `configs/`, `src/`, `scripts/`, `tests/`, `runs/`, `tmp/`, `wandb/` — directories.

### `src/` layout (reuse exp-2 heavily)
- `src/environments/` **[copy from exp-2]** — `craftax_wrapper.py` (63×63×3, 17 actions, 9×9 tile grid), `dummy_env.py`.
- `src/agents/replay_buffer.py` **[edit from exp-2]** — add optional `gaze_idx` column to transitions; bump `BUFFER_VERSION`.
- `src/agents/networks/cnn_encoder.py` **[copy from exp-2]** — 63×63 → 512-dim.
- `src/agents/networks/q_network.py` **[edit from exp-2]** — extend `DuelingQNetwork` with a third head branching from the shared 512-dim features:
  ```
  gaze_head = Linear(512→256) → ReLU → Linear(256→81)
  ```
  `forward()` returns `(q_values, gaze_logits)`; factory `create_q_network` gets `gaze_num_tiles=81`.
- `src/agents/dqn_agent.py` **[edit from exp-2]**:
  - `DQNConfig` gains `gaze_num_tiles=81`, `gaze_loss_weight=1e-3`, `gaze_policy ∈ {"fixed_center","random","learned"}`, `gaze_entropy_beta=0.0` (fallback flag).
  - `select_action()`: after q forward, sample/argmax a gaze tile per policy; cache `self.last_gaze_idx` and `self.last_gaze_log_prob`; return `(action, gaze_idx)`.
  - `_update_network()`: add REINFORCE-style gaze loss `-(log_prob * |td_error|.detach()).mean() * gaze_loss_weight`, plus optional `+ β · H(π_gaze)` if `gaze_entropy_beta > 0`.
- `src/sensory/wrapper.py` **[new]** — `FoveatedObservationWrapper(gym.ObservationWrapper)`:
  - At init, pre-compute 81 distance matrices `self._dist[81, 63, 63]` (one per tile center at 7-px stride), ~1.3 MB.
  - `set_gaze(tile_idx: int)` selects one precomputed matrix; `set_gaze(-1)` = identity passthrough (for baselines).
  - `observation()`: apply radially-ramping Gaussian blur — `sigma(d) = min(peripheral_blur, base_blur + falloff · max(0, d − fovea_radius))`.
- `src/sensory/__init__.py` **[new]** — exports.
- `src/rewards/` **[copy from exp-2]** — fixed reward weights from exp-0 GA (curiosity=1.0, exploration=0.5, skill=2.0, death=5.0, entropy=0.05).
- `src/training/trainer.py` **[edit from exp-2]**:
  - In the step loop, replace `agent.select_action(obs)` with `(action, gaze_idx) = agent.select_action(obs)`.
  - Call `wrapper.set_gaze(gaze_idx)` **before** `env.step(action)` so the next observation reflects the gaze.
  - Pass `gaze_idx` into `agent.store_transition(...)`.
  - Evaluation always uses `gaze_policy=learned` with argmax; baseline runs use `fixed_center` (tile 40) or `random`.
- `src/training/runner.py` **[copy from exp-2]** — resumability via `results.json` per seed.
- `src/design_spaces/base.py` **[copy from exp-1]** — `DesignSpace` protocol unchanged.
- `src/design_spaces/fovea.py` **[new]** — 4-D continuous space, `decode(x ∈ [0,1]⁴) → FoveaHP(fovea_radius, blur_sigma, peripheral_blur, gaze_loss_weight)`.
- `src/baselines/_common.py` **[edit from exp-1]** — port `OptimizerResult`, `Tracer`; drop `RewardWeightChromosome` import, make generic over `DesignSpace`.
- `src/baselines/bayesian_opt.py` **[copy from exp-1]** — Optuna TPE, unchanged interface.
- `src/baselines/random_search.py` **[copy from exp-1]** — kept as sanity floor.
- `src/analysis/` **[copy from exp-2]** — statistics, bootstrap CIs, Hedges' g, Holm-Bonferroni, visualization.
- `src/utils/` **[copy from exp-2]** — logging, seed, WandB integration.

### `configs/` (Hydra)
- `configs/default.yaml` **[edit from exp-2]** — `wandb_project: exp-3-foveated-vision`; `experiment.device: cuda` (guideline §1).
- `configs/agent/dqn.yaml` **[edit from exp-2]** — add `gaze_num_tiles: 81`, `gaze_loss_weight: 1e-3`, `gaze_policy: learned`, `gaze_entropy_beta: 0.0`, `use_per: false` (avoid prioritized replay × gaze-head interactions).
- `configs/reward/intrinsic.yaml` **[copy from exp-2]**.
- `configs/task/craftax_classic.yaml` **[copy from exp-2]**.
- `configs/design_space/fovea.yaml` **[new]** — bounds: `fovea_radius ∈ [4,16]`, `blur_sigma ∈ [0.3,2.5]`, `peripheral_blur ∈ [1.5,6.0]`, `gaze_loss_weight ∈ [1e-4,1e-2]` (log).
- `configs/optimizer/tpe.yaml` **[copy from exp-1]**.
- `configs/experiment/phase0_smoke.yaml`, `phase1_gaze_comparison.yaml`, `phase2_hp_search.yaml`, `phase3_reeval.yaml` **[new]** — per-phase condition lists.

### `scripts/`
- `scripts/quick_test.py` **[new]** — no-JAX smoke (dummy_env, learned gaze, 500 steps, assert loss decreases and gaze entropy drops).
- `scripts/run_phase0_smoke.py` **[new]** — CPU + CUDA smoke; 1 seed × 5k steps each; prints deadlock-or-pass verdict.
- `scripts/run_phase1_gaze_comparison.py` **[new]** — 3 policies × 10 seeds × 50k steps.
- `scripts/run_phase2_hp_search.py` **[new]** — BO-TPE, 48 evals × 3 seeds/eval at 50k steps.
- `scripts/run_phase3_reevaluate.py` **[new]** — top-5 from Phase 2, paired offsets (+10k, +20k) at h=100 & h=200.
- `scripts/analyze_phase1.py`, `analyze_phase2.py`, `analyze_phase3.py` **[new, pattern from exp-1]** — bootstrap CIs, Hedges' g + Holm-Bonferroni, critical-difference diagram (Phase 2), winner's-curse gap table (Phase 3).

### `tests/`
- `tests/test_foveated_wrapper.py` **[new]** — (a) shape preservation, (b) `set_gaze(40)` vs `set_gaze(0)` produces different outputs on identical inputs (the race-condition sentinel test), (c) `set_gaze(-1)` is identity.
- `tests/test_gaze_head.py` **[new]** — q_network returns correct shapes; gradients flow through both heads.
- `tests/test_gaze_loss.py` **[new]** — zero TD error → zero gaze gradient; nonzero TD error → gaze logits shift toward the attended tile.
- `tests/test_optimizers.py` **[copy from exp-1]** — verify BO works on the fovea design space.

---

## Implementation order

1. **Scaffold** — copy directories from exp-2, edit `pyproject.toml` name/deps, `uv sync` on Mac.
2. **`FoveatedObservationWrapper`** + `test_foveated_wrapper.py`. Must pass before touching anything else.
3. **Q-network gaze head** + `test_gaze_head.py`.
4. **Agent `select_action` caching + gaze loss in `_update_network`** + `test_gaze_loss.py`.
5. **Trainer integration** — set_gaze-before-step, store gaze_idx with transition. Run `scripts/quick_test.py` on dummy_env.
6. **`src/design_spaces/fovea.py`** + **`src/baselines/bayesian_opt.py` port** + `test_optimizers.py`.
7. **Phase scripts + configs** — `run_phase0_smoke.py` first.
8. **Analysis scripts** — borrow heavily from `exp-1/scripts/analyze_phase1.py`.

---

## Phase breakdown

All phases follow the `runs/YYYY-MM-DD_HH-MM_NNN-description/` convention with `run.md`, `diff.patch`, `config.yaml`, `dispatch.log`, and `seeds/<cond>_seed_<NNNN>/{metadata.json, results.json}`. WandB logging mandatory (`wandb_project: exp-3-foveated-vision`).

| Phase | Purpose | Runs | Budget | Wall-time on worker-1 |
|---|---|---|---|---|
| **0** Smoke | Infra + CUDA-deadlock check (1 seed CPU, 1 seed CUDA, 5k steps, learned gaze) | 2 | ~1 GPU-h | ~1 h |
| **1** Gaze comparison | fixed-center / random / learned × n=10 × 50k steps | 30 | ~75 GPU-h | ~15-20 h @ max-per-worker=4 |
| **2** HP search (BO-TPE) | 48 evals × 3 seeds/eval × 50k steps | 144 | ~360 GPU-h-CPU equiv | ~40-50 h @ max-per-worker=4 |
| **3** Winner's-curse reeval | Top-5 Phase-2 candidates × paired offsets (+10k, +20k) × h=100 + h=200 | 20 | ~10 GPU-h | ~3 h |
| **Total** | | **196 runs** | **~450 GPU-h equiv** | **~60-75 wall-h** |

**Phase 0 gates:**
- CUDA smoke runs 5k steps without hang → proceed with GPU for Phase 1.
- If CUDA deadlocks → fall back to CPU, add ~40% wall-time to all phases, proceed.

**Phase 1 exit criteria (stats, frozen pre-analysis):**
- Primary: learned-gaze mean final-eval success rate > fixed-center at Holm-Bonferroni-corrected p<0.01, Hedges' g ≥ 0.5.
- Secondary: learned-gaze > random at same bar.
- Figure: learning curves (3 lines, 95% bootstrap CIs); gaze-tile heatmap over training.

**Phase 2 exit criteria:**
- Anytime AUC curve for BO-TPE vs Random Search (RS as floor).
- Top-5 HP configs retained for Phase 3.

**Phase 3 exit criteria (the exp-1-linking result):**
- Winner's-curse gap table at h=100 and h=200; gap grows/shrinks vs exp-1's reward-weight numbers.
- Report whether Phase-2 ranking holds post-correction.

---

## Worker-1 execution plan

**Mount/path.**
- Mac source: `/Users/ivantha/workspace/atlas-rl/exp-3-foveated-vision/`
- Worker-1 view: `/mac/workspace/atlas-rl/exp-3-foveated-vision/`
- Local venv: `/home/ivantha/projects/exp-3-foveated-vision/.venv/` (per-worker, not symlinked).

**Dispatch pattern.**
```bash
# From Mac, inside parent repo
python scripts/dispatch.py --project exp-3-foveated-vision --workers worker-1 \
    --max-per-worker 4 \
    -- uv run python scripts/run_phase1_gaze_comparison.py
```

**Persistence.** All long runs inside a tmux session on worker-1: `ssh worker-1 -t tmux new -A -s exp3-phase<N>`. Detach with Ctrl-b d; reattach `tmux attach -d -t exp3-phase<N>`.

**Utilization ramp.**
1. Phase 0 at `--max-per-worker=1` (observe VRAM + thread load via `nvidia-smi dmon -s u -d 10`).
2. Phase 1 launches at `--max-per-worker=2` (default); scale to `4` if VRAM < 8 GB/run and no thread contention.
3. Phases 2–3 at `--max-per-worker=4` if the preceding phase was stable; `6` is the worker-1 thread ceiling (8C/16T) and only considered if monitoring shows headroom.

**Environment variables (dispatcher sets automatically):**
- `JAX_PLATFORM_NAME=cpu` — keep JAX-Craftax off the GPU.
- `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128` — reduce fragmentation.

---

## Crash-avoidance, exp-3 specific

1. **aux+CUDA+Craftax deadlock.** Phase 0 CUDA smoke is the gate. If it hangs, `cudnn.benchmark=False` then CPU fallback. Never run Phase 1+ unless Phase 0 CUDA either passes or is explicitly downgraded to CPU.
2. **Gaze-head collapse.** Log `gaze_entropy`, top-1 tile freq, tile-visit histogram to WandB each epoch. If `gaze_entropy < 0.5 · log(81)` at step 10k in Phase 1, stop the condition and re-run with `gaze_entropy_beta=0.01`.
3. **Observation-gaze race condition.** `test_foveated_wrapper.py` has an assertion that changing gaze changes the wrapped output. CI runs this on every commit.
4. **Replay buffer schema drift.** `BUFFER_VERSION` bumped; loader rejects mismatched. No silent data corruption.
5. **Reeval seed locking.** Phase 3 uses the same `seed_offset ∈ {10000, 20000}` convention as `exp-1/scripts/reevaluate.py`. Copy that file's seed-math verbatim to avoid drift.
6. **Partial-phase recovery.** All runners skip existing `results.json` per seed (exp-2 pattern at `src/training/runner.py` lines 86-92). Killing and restarting dispatch is safe.
7. **Monitoring cadence.** Tail WandB within 5 min of launching each phase; kill if train/loss is NaN/Inf or episode_return stuck at 0 for >5k steps.

---

## Critical files to reuse (by path)

| Purpose | Source |
|---|---|
| Craftax env wrapper | `exp-2-progressive-sensory-development/src/environments/craftax_wrapper.py` |
| CNN encoder (63×63 → 512) | `exp-2-progressive-sensory-development/src/agents/networks/cnn_encoder.py` |
| Dueling Q-network (extend) | `exp-2-progressive-sensory-development/src/agents/networks/q_network.py` lines 131-203 |
| Pre-compute distance pattern | `exp-2-progressive-sensory-development/src/sensory/wrapper.py` lines 49-56 |
| Trainer `set_progress` call site (swap for `set_gaze`) | `exp-2-progressive-sensory-development/src/training/trainer.py` lines 174-182 |
| Resumability contract | `exp-2-progressive-sensory-development/src/training/runner.py` lines 86-92 |
| BO-TPE baseline | `exp-1-cross-space-optimizer-comparison/exp1/baselines/bayesian_opt.py` |
| DesignSpace protocol | `exp-1-cross-space-optimizer-comparison/exp1/design_spaces/base.py` |
| Phase-analysis template | `exp-1-cross-space-optimizer-comparison/scripts/analyze_phase1.py` |
| Winner's-curse reeval logic | `exp-1-cross-space-optimizer-comparison/scripts/reevaluate.py` |
| Dispatcher | `scripts/dispatch.py` (parent repo) |
| Experiment guidelines | `project/experiment-guidelines.md`, `project/cluster-operations.md`, `project/experiment-tracking.md` |

---

## Verification plan

### Unit / integration (before any dispatch)
- `uv run pytest tests/ -v` → all green.
- `uv run python scripts/quick_test.py` → dummy-env 500-step run, gaze entropy drops, loss non-NaN.

### Phase 0 (worker-1)
- `scripts/run_phase0_smoke.py` CPU variant: 5k steps completes, `results.json` written, WandB run visible.
- CUDA variant: 5k steps completes OR hangs within 5 min. Record verdict in `runs/…_phase0-smoke/run.md`.

### Phase 1 correctness checks (before claiming exit)
- Learning curves saved; 3 conditions each with n=10 seeds.
- `analyze_phase1.py` outputs pairwise Hedges' g table + Holm-corrected p-values.
- Gaze-tile heatmap non-uniform for learned condition (visual sanity).

### Phase 2 correctness checks
- BO-TPE anytime curve monotone-ish non-decreasing best-so-far.
- Top-5 candidates identified and dumped to `tmp/phase2/top5.json`.

### Phase 3 correctness checks
- Reeval matches exp-1's winner's-curse table schema (method, n, gap, std, p).
- Paired-seed fidelity verified: reeval result at offset=10000 vs offset=20000 correlated.

### Publication-quality criteria
- n=10 seeds × 3 gaze policies, Holm-corrected p<0.01 on primary.
- Bootstrap 95% CIs (10k resamples), Hedges' g with bias correction.
- BO anytime curves with 95% CI bands.
- Winner's-curse gap reported at h=100 and h=200 with paired offsets — directly comparable to exp-1's Table 3.

---

## Commit policy

Follow the project convention: one commit per phase boundary and before each dispatch. Each commit must include the `runs/<run>/run.md`, `diff.patch`, and updated config before the dispatch happens. No experiment result lives on disk without a git SHA in its `metadata.json`.

Final planned commits:
1. `exp-3: scaffold + FoveatedObservationWrapper + tests`
2. `exp-3: gaze head on DuelingQNetwork + agent integration`
3. `exp-3: trainer gaze dispatch + dummy-env smoke passes`
4. `exp-3: design space + BO baseline port from exp-1`
5. `exp-3: phase 0 smoke (worker-1)` — with results
6. `exp-3: phase 1 gaze comparison results (n=10)` — with analysis
7. `exp-3: phase 2 BO HP search results` — with top-5 + anytime curves
8. `exp-3: phase 3 winner's-curse reeval` — paper-ready tables/figures
