# exp-4-emergent-foveation — Plan

## Context

**Thesis arc.** Title: *"From Sensors to Perception: Evolving Open-World Game Agents with Reinforcement Learning."* exp-3 delivered the perception half by *prescribing* foveation (hand-designed Gaussian ring + 81-way discrete gaze). The central weakness of exp-3 as a dissertation chapter is that foveation is assumed, not derived. exp-4 asks the complementary, stronger question: **does a learned attention mechanism, given only a bandwidth constraint, *discover* foveation-like structure on its own?**

**Why this is groundbreaking (with less compute).** It inverts exp-3's contribution — rather than tuning a prescribed perceptual structure, it tests whether that structure emerges from task + bandwidth alone. It reuses exp-3's infrastructure almost verbatim (env wrapper, Q-net, dispatcher, reeval methodology), so the novelty per GPU-hour is high. The winner's-curse reeval (exp-1/exp-3 methodology) extends into a third design space, reinforcing that contribution.

**Locked design decisions (from brainstorming Q&A).**
- **Attention form:** soft mask over 81 tiles (9×9 grid over 63×63 obs). Directly comparable to exp-3's discrete 81-tile gaze.
- **Bottleneck:** entropy penalty `−β · H(mask).mean()` on the softmax mask. Single-scalar β sweep.
- **Mask application:** per-tile modulated blur. `σ(tile) = σ_max · (1 − mask[tile])`. Sharp where the mask is high, blurred where the mask is low.
- **Scope:** Tier 2 — Phases 0-3 including winner's-curse reeval on top-3 β values.
- **Target machine:** `ivantha-worker-1` (RTX 3090, 24 GB VRAM, 8C/16T, 48 GB RAM).
- **Dispatcher:** `scripts/dispatch.py` at repo root. `JAX_PLATFORM_NAME=cpu` auto-set; `experiment.device=cuda` per guideline §1.

## Core claim & success criteria

**Primary claim (Phase 2).** As β increases from 0, the 81-tile attention mask becomes peakier; at a mid-β value, the mask develops a **foveation-like spatial structure** (single peak + graded radial falloff) *without* any spatial prior in the loss or architecture. Operationalized as two measurements:

1. **Peak concentration:** fraction of mask mass on the top-1 tile, compared to the uniform null (1/81 ≈ 0.012).
2. **Radial coherence:** Pearson r between mask value and Chebyshev distance to top-1 tile, averaged over episodes. Negative r with large magnitude indicates foveation-like falloff.

**Secondary claim (Phase 1).** Learned IB attention at best-β matches or beats exp-3's winner (trial-9 prescribed fovea) on fitness, at Holm-corrected p<0.05 with n=10 seeds. Non-inferiority is sufficient; strict dominance is upside.

**Tertiary claim (Phase 3).** Winner's-curse gap on β is smaller than exp-3's 4-D fovea HP gap (mean gap +8.9pp), because β is a single well-behaved scalar. This is a *methodological* side-result: bandwidth bottleneck HP spaces are less susceptible to BO-style winner's curse than multi-dim fovea HP spaces. If the gap is instead equal or larger, that is itself publishable as evidence that winner's curse is design-space-structure-independent.

## Repository scaffold

Create `/Users/ivantha/workspace/atlas-rl/exp-4-emergent-foveation/` mirroring exp-3. Legend: **[copy]** verbatim from exp-3, **[edit]** copied then modified, **[new]** written from scratch.

### Top-level
- `pyproject.toml` **[edit from exp-3]** — name → `exp-4-emergent-foveation`. No new deps required.
- `README.md`, `AGENTS.md`, `PLAN.md` **[new]** — mirror exp-3; `PLAN.md` = the final version of this document.
- `.gitignore` **[copy from exp-3]**.
- `configs/`, `src/`, `scripts/`, `tests/`, `runs/`, `tmp/`, `wandb/` — directories.

### `src/` layout
- `src/environments/` **[copy from exp-3]** — craftax_wrapper.py, dummy_env.py. Unchanged.
- `src/sensory/attention_wrapper.py` **[new]** — `LearnedAttentionWrapper(gym.ObservationWrapper)`:
  - At init, precompute a **5-level blur pyramid** (level 0 = identity, level 4 = σ_max). Reuse exp-3's precomputation pattern at `exp-3-foveated-vision/src/sensory/foveated_wrapper.py:75-104`.
  - `set_mask(mask: np.ndarray)` — accepts a continuous 81-d softmax mask ∈ [0,1]^81, Σ=1. For each of 81 tiles, compute effective blur level `L(tile) = (num_levels-1) · (1 − mask[tile] · 81)` clamped to [0, num_levels-1]. Linearly interpolate between adjacent pyramid levels for the pixels in that tile. Output is the per-tile blended image.
  - `set_mask(None)` — identity passthrough (for pixel baseline).
  - A second entry point `apply_mask_torch(obs_batch, mask_batch) → blurred_batch` used during training — fully differentiable in `mask_batch` via PyTorch conv2d with precomputed Gaussian kernels. Critical: this is the path that carries ∂TD/∂mask.
- `src/sensory/__init__.py` **[new]** — exports `LearnedAttentionWrapper`, `apply_mask_torch`.
- `src/agents/replay_buffer.py` **[edit from exp-3]** — store **raw (un-blurred)** observations. The mask is reconstructed at training time from the online network, and the blur is reapplied inside the training step. Drop the stored-gaze-idx field (no longer needed). Bump `BUFFER_VERSION`.
- `src/agents/networks/cnn_encoder.py` **[copy from exp-3]** — 63×63×3 → 512-d. Unchanged.
- `src/agents/networks/q_network.py` **[edit from exp-3]** — `DuelingQNetwork.gaze_head` keeps its 81-way linear output, but is now interpreted as **softmax mask logits** rather than categorical gaze logits. `forward(x, return_gaze=True)` returns `(q_values, mask_logits)`; the agent does `softmax` on mask_logits.
- `src/agents/dqn_agent.py` **[edit from exp-3]**:
  - `DQNConfig` replaces `gaze_policy`, `gaze_loss_weight`, `gaze_entropy_beta` with:
    - `mask_beta: float = 1e-3` — entropy penalty coefficient (the primary HP).
    - `mask_policy: str = "learned" | "uniform" | "fixed_center" | "none"` — for baselines.
    - `mask_sigma_max: float = 4.0` — peripheral blur ceiling.
  - `select_action()`: forward raw obs through Q-net, extract `mask_logits`, apply softmax → `mask`. If `deterministic`, use the mask as-is; else draw `mask` itself from a temperature-softened softmax (optional ablation). Return `(action, mask)`.
  - `_update_network()` — rewritten for the differentiable pipeline:
    1. Sample a batch of **raw** (un-blurred) `(obs, action, reward, next_obs, done)`.
    2. Forward `obs` through online network → `mask_logits`; compute `mask = softmax(mask_logits)`.
    3. Apply `apply_mask_torch(obs, mask) → blurred_obs` (differentiable).
    4. Forward `blurred_obs` through online Q-head → `q_values`. TD loss as usual.
    5. Forward `next_obs` through target network with **deterministic argmax mask** (no mask-gradient through target).
    6. Add entropy term: `loss = td_loss − mask_beta · H(mask).mean()`. Note the minus sign: β>0 pushes entropy **down** (toward peaky). (If high-β runs collapse too hard, we flip sign to `+ β·H(mask)` for a uniformity-penalty ablation.)
  - No REINFORCE, no gaze index caching. Mask gradient reaches `gaze_head` through the differentiable blur.
- `src/sensory/` — drop. Replaced with `src/sensory/attention_wrapper.py` above.
- `src/training/trainer.py` **[edit from exp-3]**:
  - Replace `(action, gaze_idx) = agent.select_action(obs)` with `(action, mask) = agent.select_action(obs)`.
  - Call `wrapper.set_mask(mask)` **before** `env.step(action)` (same contract as exp-3's `set_gaze` — observation wrapper applies the mask when `observation()` is next invoked). Reference: `exp-3-foveated-vision/src/training/trainer.py:195-215`.
  - Store the **raw** observation plus `mask_entropy` scalar for logging. Do not store the mask — it's recomputable from raw obs.
  - WandB: log `mask/entropy`, `mask/top1_mass`, `mask/radial_coherence_r`, `mask/top1_tile_histogram` each eval.
- `src/training/runner.py` **[copy from exp-3]** — resumability per seed.
- `src/analysis/` **[copy from exp-3]** — bootstrap CIs, Hedges' g, Holm-Bonferroni. Add `mask_visualization.py` (new) for the β-sweep heatmap grid.
- `src/utils/` **[copy from exp-3]**.
- **Drop**: `src/design_spaces/` and `src/baselines/` — exp-4 sweeps one scalar (β). No BO is needed; a simple log-spaced grid over β is the full search.

### `configs/` (Hydra)
- `configs/default.yaml` **[edit from exp-3]** — `wandb_project: exp-4-emergent-foveation`; `experiment.device: cuda`.
- `configs/agent/dqn.yaml` **[edit from exp-3]** — replace `gaze:` block with:
  ```yaml
  mask:
    policy: learned          # learned | uniform | fixed_center | none
    beta: 1.0e-3
    sigma_max: 4.0
    pyramid_levels: 5
  ```
- `configs/reward/intrinsic.yaml`, `configs/task/craftax_classic.yaml` **[copy from exp-3]**.
- `configs/experiment/phase0_smoke.yaml` **[new]** — 1 seed × 5k steps × {learned-β=1e-3, pixel-baseline}.
- `configs/experiment/phase1_mask_comparison.yaml` **[new]** — 4 conditions × 10 seeds × 50k:
  - `pixel_baseline` (mask.policy=none)
  - `uniform_mask` (mask.policy=uniform, sanity floor — equal blur everywhere, H=log(81))
  - `prescribed_fovea_trial9` (re-runs exp-3's winner for head-to-head — reuses exp-3 foveated_wrapper code, gated by a flag)
  - `learned_beta_default` (mask.policy=learned, mask.beta=1e-3)
- `configs/experiment/phase2_beta_sweep.yaml` **[new]** — β ∈ {0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2} × 5 seeds × 50k (6 × 5 = 30 runs).
- `configs/experiment/phase3_reeval.yaml` **[new]** — top-3 β from Phase 2 × 2 offsets (+10000, +20000) × 3 base seeds = 18 runs.

### `scripts/`
- `scripts/quick_test.py` **[new]** — no-JAX smoke: dummy_env, 500 steps, assert (a) mask entropy decreases over training with β>0, (b) TD loss non-NaN, (c) differentiable blur passes a `torch.autograd.gradcheck` on a tiny tensor.
- `scripts/run_phase0_smoke.py` **[new]** — 5k steps, 1 seed, 2 conditions (learned β=1e-3, pixel-baseline). CPU + CUDA variants. Deadlock gate (same as exp-3 Phase 0).
- `scripts/run_phase1_mask_comparison.py` **[new]** — 4 conditions × 10 seeds × 50k.
- `scripts/run_phase2_beta_sweep.py` **[new]** — 6 β values × 5 seeds × 50k. Emits `tmp/phase2/trials.jsonl` with per-β aggregate fitness + emergence metrics.
- `scripts/run_phase3_reevaluate.py` **[new]** — top-3 β × paired offsets × 3 base seeds. Reuses `exp-3-foveated-vision/scripts/run_phase3_reevaluate.py` seed-math verbatim.
- `scripts/gen_phase*_commands.py` **[new, pattern from exp-3]** — emit `commands.txt` for `dispatch.py --commands-file`.
- `scripts/analyze_phase1.py` **[new]** — bootstrap CIs, Hedges' g + Holm.
- `scripts/analyze_phase2.py` **[new]** — β-vs-fitness curve, β-vs-peak-concentration curve, β-vs-radial-coherence curve, 6-panel mask heatmap grid (one per β).
- `scripts/analyze_phase3.py` **[new]** — winner's-curse gap table in exp-3 schema.

### `tests/`
- `tests/test_attention_wrapper.py` **[new]**:
  - Shape preservation.
  - **Differentiability sentinel**: `torch.autograd.gradcheck(apply_mask_torch, (obs, mask))` passes on a 8×8 toy obs with 2×2 tile grid.
  - Identity: `set_mask(uniform_81)` with σ_max=0 equals the raw observation.
  - Peaked mask: `set_mask(onehot@tile40)` leaves tile 40 sharp and maximally blurs the rest.
- `tests/test_mask_loss.py` **[new]**:
  - Entropy loss zero when mask is one-hot.
  - Entropy loss is `log(81)` when mask is uniform.
  - Gradient of `−β·H(mask)` w.r.t. mask_logits has correct sign (pushes toward peakier with β>0).
- `tests/test_gradient_path.py` **[new]** — the critical end-to-end test: change `mask_beta`, run 200 training steps, verify `mask/top1_mass` increases for larger β and stays near 1/81 for β=0.
- `tests/test_q_network.py` **[copy from exp-3's test_gaze_head.py, renamed]**.

## Phase breakdown

All phases use `runs/YYYY-MM-DD_HH-MM_NNN-description/` layout with `run.md`, `diff.patch`, `config.yaml`, `env.lock`, `tasks.txt`, `dispatch.log`, and `seeds/<cond>_seed_<NNNN>/{metadata.json, results.json}`. WandB is mandatory.

| Phase | Purpose | Runs | Budget | Wall-time on worker-1 |
|---|---|---|---|---|
| **0** Smoke | Infra + CUDA-deadlock check + gradcheck + mask collapse sanity | 2 | ~1 GPU-h | ~1 h |
| **1** Mask comparison | pixel / uniform / prescribed-trial9 / learned-β=1e-3 × n=10 × 50k | 40 | ~100 GPU-h | ~20-25 h @ max-per-worker=4 |
| **2** β sweep | 6 β × 5 seeds × 50k steps | 30 | ~75 GPU-h | ~15-20 h @ max-per-worker=4 |
| **3** Winner's-curse reeval | top-3 β × 2 offsets × 3 base seeds × 50k | 18 | ~45 GPU-h | ~10 h @ max-per-worker=4 |
| **Total** | | **90 runs** | **~220 GPU-h** | **~45-55 wall-h** |

### Phase 0 exit gates
- CUDA smoke runs 5k steps without hang → continue on GPU.
- CUDA deadlocks → fall back to `experiment.device=cpu`, add ~40% wall-time to Phases 1-3.
- `test_gradient_path.py` passes locally on Mac before dispatching Phase 1.

### Phase 1 exit criteria (pre-registered, frozen before analysis)
- **Non-inferiority:** `learned_beta_default` vs `prescribed_fovea_trial9` — 95% CI on Δ fitness excludes −0.05. If so, the learned IB mask is within 5pp of exp-3's hand-tuned winner at the default β.
- **Dominance over pixel:** `learned_beta_default` > `pixel_baseline` at Holm-corrected p<0.01, Hedges' g ≥ 0.4.
- **Sanity:** `uniform_mask` < `pixel_baseline` (since uniform blur is pure information destruction). If this fails, the blur pyramid is broken.
- **Figure:** 4-line learning curves with 95% bootstrap CIs; mask-entropy trajectory for the learned condition.

### Phase 2 exit criteria (the emergence claim)
- **Peak concentration curve:** top-1 tile mass as a function of β is monotone non-decreasing. At β ≈ 1e-3 (or whichever is the performance peak), top-1 mass ≥ 0.10 (8× the uniform null).
- **Radial coherence curve:** Pearson r(mask, distance-to-top-1) at the performance-peak β has magnitude ≥ 0.3 (foveation-like). Report whether this r is significantly different from zero with bootstrap.
- **Performance-β tradeoff:** fitness as a function of β is concave (there's an interior maximum) or flat. A concave curve is the strong result: "bandwidth is useful but excess bandwidth hurts."
- **Figure 1 (headline):** 6-panel grid, one mask heatmap per β, averaged over the late-training window.
- **Figure 2:** two-axis plot of fitness and radial-coherence vs β.

### Phase 3 exit criteria
- Winner's-curse gap table in exp-3's Table-3 schema: per-β Phase-2 mean, reeval mean, gap, survives?
- Report whether the *ranking* among the top-3 β values survives reeval.
- Paired-offset seed-fidelity check (reuse exp-3 plan §167).

## Worker-1 execution plan

**Paths.**
- Mac source: `/Users/ivantha/workspace/atlas-rl/exp-4-emergent-foveation/`
- Worker-1 view: `/mac/workspace/atlas-rl/exp-4-emergent-foveation/`
- Local venv: `/home/ivantha/projects/exp-4-emergent-foveation/.venv/` (per-worker, not symlinked).

**Setup on worker-1 (one-time).**
```bash
ssh worker-1
mkdir -p ~/projects/exp-4-emergent-foveation
ln -s /mac/workspace/atlas-rl/exp-4-emergent-foveation/* ~/projects/exp-4-emergent-foveation/
cd ~/projects/exp-4-emergent-foveation
uv sync
```

**Dispatch pattern.**
```bash
# From Mac, inside repo root
python scripts/dispatch.py \
    --project exp-4-emergent-foveation \
    --workers worker-1 \
    --max-per-worker 4 \
    -- uv run python scripts/run_phase1_mask_comparison.py
```

**Persistence.** Long phases run inside a tmux session on worker-1: `ssh worker-1 -t tmux new -A -s exp4-phase<N>`. Detach with Ctrl-b d; reattach `tmux attach -d -t exp4-phase<N>`.

**Utilization ramp.**
1. Phase 0 at `--max-per-worker 1` (observe VRAM + thread load via `nvidia-smi dmon -s u -d 10`).
2. Phase 1 at `--max-per-worker 2`, scale to 4 if VRAM < 8 GB/run and no thread contention.
3. Phases 2-3 at `--max-per-worker 4`; 6 is the worker-1 thread ceiling (8C/16T) and only if monitoring shows headroom.

**Environment variables (dispatcher sets automatically):**
- `JAX_PLATFORM_NAME=cpu`
- `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128`

## Crash avoidance (exp-4 specific)

1. **Differentiable-blur gradient rot.** `apply_mask_torch` must pass `gradcheck` in `test_attention_wrapper.py` before any dispatch. If `mask/top1_mass` doesn't change over training for β=0 vs β=1e-3 in Phase 0 smoke, the gradient path is broken.
2. **Mask collapse at high β.** If mask collapses to one-hot in the first 1k steps of Phase 2, the agent loses information and cannot learn. Monitor `mask/entropy` — if entropy hits < 0.1 · log(81) before step 2k on any seed, stop the condition, log a note in `run.md`, and continue the sweep with that β marked "degenerate."
3. **Mask-encoder co-adaptation collapse.** If all seeds at any β converge to attending to a single corner tile regardless of observation, the gaze head is exploiting a trivial shortcut. Detection: if `mask/top1_tile_histogram` concentration >0.5 on a single tile across a whole evaluation batch, flag and diagnose before proceeding.
4. **CUDA deadlock with Craftax.** Same as exp-2 aux+CUDA case. Phase 0 CUDA smoke is the gate. If it hangs → `cudnn.benchmark=False` → if still hangs → CPU fallback.
5. **Replay buffer schema drift.** Bump `BUFFER_VERSION`; loader rejects mismatched. No silent data corruption.
6. **Reeval seed locking.** Phase 3 uses `seed_offset ∈ {10000, 20000}` identical to exp-3's Phase 3. Copy the seed-math verbatim from `exp-3-foveated-vision/scripts/run_phase3_reevaluate.py`.
7. **Partial-phase recovery.** All runners skip existing `results.json` per seed (exp-3 pattern). Killing and restarting dispatch is safe.
8. **Monitoring cadence.** Tail WandB within 5 min of launching each phase; kill if train/loss is NaN/Inf or `episode_return` stuck at 0 for >5k steps.

## Critical files to reuse (by path)

| Purpose | Source |
|---|---|
| Craftax env wrapper | `exp-3-foveated-vision/src/environments/craftax_wrapper.py` |
| CNN encoder (63×63 → 512) | `exp-3-foveated-vision/src/agents/networks/cnn_encoder.py` |
| Dueling Q-net (extend) | `exp-3-foveated-vision/src/agents/networks/q_network.py` (lines 131-236) |
| Pre-compute blur pyramid | `exp-3-foveated-vision/src/sensory/foveated_wrapper.py` (lines 75-104, 127-154) |
| set-mask-before-step contract | `exp-3-foveated-vision/src/training/trainer.py` (lines 195-215) |
| Resumability contract | `exp-3-foveated-vision/src/training/runner.py` |
| Phase-analysis template | `exp-3-foveated-vision/scripts/analyze_phase1.py` (when it exists) |
| Winner's-curse reeval logic | `exp-3-foveated-vision/scripts/run_phase3_reevaluate.py` |
| Dispatcher | `scripts/dispatch.py` (parent repo) |
| Experiment guidelines | `project/experiment-guidelines.md`, `project/cluster-operations.md`, `project/experiment-tracking.md` |
| Knowledge base: worker-1 specs | `~/knowledge/machines/` |

## Fitness function

Same as exp-0 / exp-1 / exp-3 for comparability:
```
fitness = 0.4 · success_rate + 0.3 · efficiency + 0.3 · normalized_reward
```

## Verification plan

### Unit / integration (before any dispatch, local on Mac)
- `uv run pytest tests/ -v` → all green. Particularly `test_attention_wrapper.py` (gradcheck) and `test_gradient_path.py` (β sanity).
- `uv run python scripts/quick_test.py` → dummy-env 500-step run, mask entropy drops for β=1e-3, loss non-NaN.

### Phase 0 (worker-1)
- `run_phase0_smoke.py` CPU variant: 5k steps completes, `results.json` written, WandB run visible, `mask/entropy` non-constant.
- CUDA variant: 5k steps completes OR hangs within 5 min. Record verdict in `runs/…_phase0-smoke/run.md`.

### Phase 1 correctness checks
- Learning curves saved; 4 conditions × n=10 seeds.
- `analyze_phase1.py` outputs pairwise Hedges' g table + Holm-corrected p-values.
- Mask heatmap for learned condition non-uniform (visual sanity).

### Phase 2 correctness checks
- β sweep produces monotone non-decreasing peak-concentration curve.
- 6-panel mask heatmap grid shows visual progression from uniform (β=0) to peaked (β=1e-2).
- At least one β value shows interior performance peak (fitness higher than pixel baseline AND higher than extremes).

### Phase 3 correctness checks
- Reeval table matches exp-3 schema.
- Paired-seed fidelity: reeval result at offset=10000 vs offset=20000 correlation reported.

### Publication-quality criteria
- Phase 1: n=10 seeds × 4 conditions, Holm-corrected p<0.01 on primary.
- Phase 2: 6 β values × 5 seeds, emergence metrics with 95% bootstrap CIs.
- Phase 3: winner's-curse gap at h=100 with paired offsets — directly comparable to exp-3 Table 3.

## Implementation order

1. **Scaffold** — copy directories from exp-3, edit `pyproject.toml` name, `uv sync` on Mac.
2. **`LearnedAttentionWrapper` + blur pyramid + `apply_mask_torch`** + `test_attention_wrapper.py`. Gradcheck must pass.
3. **Q-network softmax-mask reinterpretation** + `test_q_network.py`.
4. **Agent rewrite** — remove REINFORCE; add differentiable-blur training path; add entropy loss — + `test_mask_loss.py` + `test_gradient_path.py`.
5. **Trainer integration** — set-mask-before-step, raw-obs storage. Run `scripts/quick_test.py` on dummy_env.
6. **Phase 0 smoke** on worker-1 CUDA + CPU. Confirm no deadlock and β-dependency of entropy.
7. **Phase 1 comparison** → analyze.
8. **Phase 2 β sweep** → analyze → identify top-3 β.
9. **Phase 3 reeval on top-3 β** → winner's-curse table.
10. **Paper-ready figures + thesis chapter draft.**

## Commit policy

One commit per phase boundary and before each dispatch. Each commit includes the `runs/<run>/run.md`, `diff.patch`, and updated config before the dispatch happens. No experiment result lives on disk without a git SHA in its `metadata.json`.

Planned commits:
1. `exp-4: scaffold + LearnedAttentionWrapper + differentiable blur + tests`
2. `exp-4: softmax mask head on DuelingQNetwork + agent integration`
3. `exp-4: trainer differentiable pipeline + dummy-env smoke passes`
4. `exp-4: phase 0 smoke (worker-1)` — with results
5. `exp-4: phase 1 mask-comparison results (n=10)` — with analysis
6. `exp-4: phase 2 β-sweep results + mask heatmap grid` — headline figure
7. `exp-4: phase 3 winner's-curse reeval on top-3 β` — paper-ready tables/figures

## Out of scope (explicit YAGNI)

- No BO / no TPE / no 4-D HP search. β is the only HP; a log-spaced grid is sufficient.
- No architecture search over mask head size or pyramid depth. Fixed.
- No multi-task / cross-reward ablation. That is Tier 3, deferred.
- No per-pixel mask. 81-tile is sufficient for the emergence claim and preserves exp-3 comparability.
- No new intrinsic reward weights. Fixed exp-0 GA weights (curiosity=1.0, exploration=0.5, skill=2.0, death=5.0, entropy=0.05).
