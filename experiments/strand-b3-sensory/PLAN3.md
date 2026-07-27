# Plan 3: Symbolic Knowledge Transfer for Pixel-Based RL in Craftax

## Context

Two completed experiment campaigns produced negative results:

1. **Plan 1 — Visual Sensory Curriculum** (~670 runs, 45 GPU-hours, n=30): Bio-inspired observation degradation (blur, resolution, FOV, color) provides only a transient +8-10pp advantage at 2.5k-10k steps that vanishes completely by 12.5k steps. Multi-dimensional degradation is actively harmful (d=-1.16 at 50k). Root cause: the CNN encoder adapts to full-resolution input within ~10k steps regardless of prior training.

2. **Plan 2 — Privileged Perception Distillation** (stopped at Step 1, n=3): Symbolic baseline (38.3%) unexpectedly underperformed pixel baseline (60.7%) at 25k steps. The symbolic agent showed 70-82% mid-training success but collapsed at eval — classic overfitting from an overparameterized MLP (3x512, no regularization) with only 25k transitions. Abandoned prematurely at n=3.

**New approach**: Instead of degrading pixel observations or requiring a strong symbolic teacher, use symbolic observations as **training-time scaffolding** via two independent mechanisms:
- **Auxiliary prediction**: Force the CNN encoder to learn richer features by predicting symbolic state
- **Symbolic exploration**: Replace lossy pixel hashing with semantically meaningful symbolic hashing for count-based exploration bonuses

Both approaches use symbolic observations only during training. At evaluation, the agent uses only pixel observations.

**Worker**: All training dispatched to `worker-0` only.

---

## Thread A: Auxiliary Symbolic Prediction (PRIMARY)

### Hypothesis

Adding an auxiliary MSE loss that predicts 1345-dim symbolic observations from CNN features will force the encoder to learn richer representations, improving final pixel-only policy quality.

### Why this should work

- Does NOT require a strong symbolic teacher (unlike distillation)
- Auxiliary tasks have robust empirical support (UNREAL, SAC-AE)
- Provides dense, grounded supervision at every step (vs sparse extrinsic rewards)
- The existing `DistillationDQNAgent` with `mode="auxiliary_prediction"` already implements this
- `AuxiliaryHead` (512 -> 256 -> 1345) and MSE loss are already coded

### Conditions

| # | Name | `aux_weight` |
|---|---|---|
| 1 | `pixel_baseline` | N/A |
| 2 | `aux_w0.1` | 0.1 |
| 3 | `aux_w0.5` | 0.5 |
| 4 | `aux_w1.0` | 1.0 |
| 5 | `aux_w2.0` | 2.0 |

### Gated Steps

| Step | Seeds | Timesteps | Runs | Est. time (worker-0) | Gate |
|------|-------|-----------|------|-----------------------|------|
| A1 | 3 | 25k | 15 | ~1.5h | Any aux > pixel by >5pp mean |
| A2 | 5 | 50k | 15 | ~3h | Best aux: p<0.15 vs pixel |
| A3 | 10 | 100k | 20 | ~4h | p<0.10, d>0.2 |
| A4 | 30 | 100k | 60 | ~12h | **p<0.05 AND d>0.3** |

### Implementation

- New script: `scripts/run_plan3_aux.py` (follows `run_distill_step1_v2.py` pattern)
- Uses existing `DistillationDQNAgent(mode="auxiliary_prediction")` and `DualObsCraftaxWrapper(mode="dual")`
- No code changes needed beyond the runner script

---

## Thread B: Symbolic-Guided Exploration (if Thread A fails)

### Hypothesis

Replacing pixel-based state hashing in the count-based exploration bonus with symbolic-observation hashing will produce more informative exploration signals, improving final performance.

### Why this should work

- Current `ExplorationBonus._hash_state()` projects 11,907-dim pixel obs to 32 bits via random projection — extremely lossy
- Symbolic obs (1345-dim) directly encode tile types, inventory, health — hashing these gives semantically meaningful counts
- Visually different but game-state-identical frames currently get different hashes; symbolic hashing fixes this
- Only affects training-time exploration signal; eval uses deterministic policy (no exploration bonus)

### Conditions

| # | Name | Description |
|---|---|---|
| 1 | `pixel_baseline` | Standard pixel DQN with pixel-hashed exploration |
| 2 | `sym_explore` | Pixel DQN with symbolic-hashed exploration bonus |
| 3 | `sym_explore_high` | Same, with `exploration_bonus` weight doubled (1.0) |
| 4 | `no_explore` | Pixel DQN with exploration bonus disabled (ablation) |

### Gated Steps

| Step | Seeds | Timesteps | Runs | Est. time (worker-0) | Gate |
|------|-------|-----------|------|-----------------------|------|
| B1 | 3 | 25k | 12 | ~1h | sym_explore > pixel by >5pp |
| B2 | 5 | 50k | 10 | ~2h | p<0.15 |
| B3 | 10 | 100k | 20 | ~4h | p<0.10, d>0.2 |
| B4 | 30 | 100k | 60 | ~12h | **p<0.05 AND d>0.3** |

### Implementation

- Modify `src/rewards/intrinsic.py`: Add `use_symbolic: bool` parameter to `ExplorationBonus.__init__()`. In `compute()`, if `use_symbolic` and `info.get("symbolic_obs")` exists, hash symbolic obs instead of pixel obs. ~10 lines changed.
- `info["symbolic_obs"]` is already available when using `DualObsCraftaxWrapper(mode="dual")`
- New script: `scripts/run_plan3_explore.py`

---

## Thread C: Combined A+B (conditional on both succeeding)

**Trigger**: Both Thread A and Thread B pass their Step 3 gates.

| # | Condition |
|---|---|
| 1 | `pixel_baseline` (cached) |
| 2 | `aux_best` (best weight from Thread A) |
| 3 | `sym_explore` (from Thread B) |
| 4 | `combined` (aux prediction + symbolic exploration) |

Tests whether the two mechanisms are complementary.

| Step | Seeds | Timesteps | Runs | Est. time (worker-0) |
|------|-------|-----------|------|-----------------------|
| C1 | 10 | 100k | 40 | ~8h |
| C2 | 30 | 100k | 120 | ~24h |

---

## Thread D: Fix Symbolic Baseline (fallback)

**Trigger**: Both Threads A and B fail at Step 1.

The symbolic baseline collapse (overfitting) is likely fixable:
- MLP encoder: 1345 -> [512, 512, 512], ~1.35M params, no regularization
- Only 25k transitions with 20k buffer (barely 1x data reuse)
- Only n=3 seeds tested

### Fixes to test (cumulative)

| Fix | Change |
|---|---|
| `+norm` | RunningMeanStd normalization on symbolic obs |
| `+decay` | Adam weight_decay=1e-4 |
| `+dropout` | Dropout(0.2) after each hidden layer |
| `+small` | Reduce hidden dims [512,512,512] -> [256,128] |

**Step D1**: 3 seeds, 25k, 5 configs (original + 4 fixes) = 15 runs
**Gate**: Any fixed symbolic > pixel_baseline (60.7%) at eval

If symbolic is fixed -> run full PLAN2 distillation pipeline (Steps 2-4).

---

## Thread E: Intrinsic Reward Scheduling (last resort)

**Trigger**: All of A, B, D fail.

| # | Schedule |
|---|---|
| 1 | `fixed` — GA-optimized weights throughout |
| 2 | `explore_early` — 0-30%: curiosity=3.0, exploration=2.0; 30-70%: skill=4.0; 70-100%: intrinsic=0 |
| 3 | `linear_decay` — All intrinsic weights decay 2x->0x over training |
| 4 | `step_off` — Full intrinsic 0-50%, then off |

Requires new `ScheduledCompositeReward` class. ~50 lines.

---

## Execution Order (Sequential: A -> B -> fallbacks)

```
Day 1:  A1 (15 runs, ~1.5h on worker-0)
        -> analyze gate
        A2 if A1 passed (15 runs, ~3h)
        -> analyze gate

Day 2:  A3 if A2 passed (20 runs, ~4h)
        -> analyze gate
        A4 if A3 passed (60 runs, ~12h) -> DONE if publishable

Day 3:  If A failed at any gate -> start B1 (12 runs, ~1h)
        B2 -> B3 -> B4 (sequential, gated)

Day 4:  If both A+B failed -> D1 (fix symbolic baseline, 15 runs)
        If D1 passes -> PLAN2 distillation pipeline

Day 5:  E (reward scheduling) if all else fails
```

**All runs dispatched to worker-0 only** via `python scripts/dispatch.py --project exp-2-progressive-sensory-development --workers worker-0 -- <command>`.

---

## Compute Budget

| Thread | Max runs | Max GPU-hours | Trigger |
|--------|----------|---------------|---------|
| A (Aux Prediction) | 110 | ~22h | Always (primary) |
| B (Sym Exploration) | 102 | ~19h | If A fails |
| C (Combined) | 160 | ~32h | If both A+B pass |
| D (Fix Symbolic) | 200 | ~40h | If both A+B fail |
| E (Reward Scheduling) | 100 | ~20h | Last resort |
| **Expected total** | **~150-250** | **~25-45h** | |

---

## Statistical Methodology

Consistent across all threads:
- **Primary metric**: Final eval success rate (100 episodes, deterministic policy)
- **Secondary metric**: AUC of checkpoint learning curves
- **Pairwise test**: Mann-Whitney U (one-sided, treatment > control)
- **Correction**: Bonferroni within each step
- **Effect sizes**: Cohen's d with Hedges' correction, Cliff's delta
- **CIs**: BCa bootstrap (10,000 resamples)
- **Publication bar**: p<0.05 AND d>0.3 (both required)

---

## Paper Narratives

### If auxiliary prediction works

**Title**: "Symbolic Auxiliary Tasks Improve Visual RL in Open-World Games"
- CNN encoder forced to learn task-relevant features (inventory, tiles, health) through auxiliary prediction
- Dense grounded supervision at every step vs sparse extrinsic rewards
- Zero eval-time overhead (auxiliary head discarded)

### If symbolic exploration works

**Title**: "Semantically Grounded Exploration Bonuses for Visual RL Agents"
- Pixel hashing is too lossy for meaningful state counting
- Symbolic hashing provides perfect state discrimination
- Principled use of privileged information during training only

### If both work

**Title**: "Privileged Symbolic Knowledge as Training-Time Scaffolding for Visual RL"
- Two complementary mechanisms: representation enrichment + exploration improvement
- Connects to asymmetric actor-critic / privileged perception literature
- Shows the bottleneck in pixel RL is information access during training, not architectural capacity

---

## Critical Files

### Existing (reuse as-is)
- `src/distillation/agent.py` — `DistillationDQNAgent`, `AuxiliaryHead`, already supports `auxiliary_prediction` mode
- `src/distillation/trainer.py` — Training loop, passes `info` dict with `symbolic_obs` to reward computation
- `src/distillation/runner.py` — Multi-seed orchestrator with resumability
- `src/environments/dual_obs_craftax_wrapper.py` — Provides pixel + symbolic observations

### To modify (Thread B only)
- `src/rewards/intrinsic.py` — Add `use_symbolic` flag to `ExplorationBonus` (~10 lines)

### To create
- `scripts/run_plan3_aux.py` — Thread A runner
- `scripts/run_plan3_explore.py` — Thread B runner (if needed)
- `scripts/run_plan3_combined.py` — Thread C runner (if needed)

---

## Verification

After each step:
1. Check `results.json` files for completeness (all seeds present)
2. Compute mean +/- std across seeds, compare against pixel baseline
3. Run statistical tests (Mann-Whitney U, Cohen's d)
4. Plot checkpoint learning curves to verify the advantage is sustained (not transient like Plan 1)
5. At publication scale: generate full statistical table + figures
6. Verify WandB logs match local results
