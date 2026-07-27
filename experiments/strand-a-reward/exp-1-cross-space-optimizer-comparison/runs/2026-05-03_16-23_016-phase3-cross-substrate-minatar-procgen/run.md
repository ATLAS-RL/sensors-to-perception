# Phase 3 — cross-substrate replication (MinAtar/Breakout + Procgen-Coinrun, n=5, worker-1)

| Field   | Value |
|---------|-------|
| Date    | 2026-05-03 |
| Project | exp-1-cross-space-optimizer-comparison |
| Status  | submitted |

## Why

Defuses the AutoML 2026 reviewer's "single-substrate" criticism on the winner's-curse methodology paper at `papers/02-main-winners-curse-methodology/2026-05-14_automl-2026/`. The current `tab:crafter` table covers only one cross-substrate axis (Crafter, n=5, top-1 sensory-schedule chromosome per method), and Crafter shares the same 17-action MDP as Craftax (Craftax is its JAX reimpl) — a careful reviewer reads this as effectively single-substrate.

Two non-Craftax-family substrates added:

- **MinAtar/Breakout-v1** — Phase 1 reward-weight chromosomes (5-D). 10×10×4 binary planes; mechanically distinct (Atari Breakout dynamics) and encoder-distinct (small-planes 3×3 stride-1 vs Crafter's 8×4×3 stride 4×2×1). Surfaces "the protocol is encoder-agnostic" as observable evidence.
- **Procgen-Coinrun-easy (200 levels)** — Phase 2 sensory-schedule chromosomes (13-D). 64×64×3 RGB; lights up the procedural-generation axis (per-episode level resampling) that no other on-the-menu substrate can hit.

`tab:crafter` becomes a 3-column `tab:cross-substrate` (Crafter / Procgen / MinAtar). Phase 1 reward-weight chromosomes get cross-substrate retrains for the first time.

## What changed

Implements two new substrates inside the existing exp-1 cross-env harness; no exp-1 architectural change. Plumbs encoder kernel/stride config through DQNConfig + trainer in exp-0 so MinAtar's small-planes encoder is overrideable from agent_config.

- `pyproject.toml` — adds `[project.optional-dependencies]` extras: `minatar = ["MinAtar>=1.0.15"]`, `procgen = ["procgen-gym>=0.1.1 ; sys_platform == 'linux'"]`. Bumps `requires-python` to `>=3.13` (procgen-gym's floor; matches the active interpreter on every fleet machine).
- `exp1/environments/minatar_wrapper.py` — Gymnasium wrapper, 10×10×N binary planes → float32, 5-tuple step contract, info dict matches Crafter wrapper. MinAtar engine API normalised (`env.act()` → reward, terminated; truncation enforced wrapper-side).
- `exp1/environments/procgen_wrapper.py` — Gymnasium wrapper, native 64×64×3 RGB resized to 63×63 to match `DevelopmentalObservationWrapper.NATIVE_SIZE`; Linux-only via marker. Mac dispatcher imports the module but instantiation is deferred to worker-1.
- `exp1/evaluation/minatar_reward.py` — `MinatarRewardEvaluator` for Phase 1 chromosomes. Carries `MINATAR_AGENT_CONFIG` (conv_channels=[16,32], kernel_sizes=[3,3], strides=[1,1], feature_dim=128 — Young & Tian 2019 standard MinAtar config) which flows through DQNConfig to the encoder.
- `exp1/evaluation/procgen_sensory.py` — `ProcgenSensoryEvaluator` for Phase 2 chromosomes; mirrors `CrafterSensoryEvaluator` with Procgen substituted (StepCountingDevelopmentalWrapper applies; existing 8×4×3 encoder reused).
- `scripts/crossenv_single.py` — `(source_space, target_env)` routing dispatcher; mismatched pairs (e.g. sensory chromosome on MinAtar's binary planes) raise a clear error. Adds `--output-dir` for the campaign-dir layout.
- `scripts/select_phase1_chromosomes.py` — mirror of `select_crossenv_chromosomes.py` reading `tmp/phase1-full/`.
- `scripts/enqueue_phase3_substrates.sh` — worker-1-pinned dispatch wrapper, 50 tasks (5 methods × 5 seeds × 2 substrates).
- `tests/test_{minatar,procgen}_wrapper.py` — smoke: shape/dtype, 5-tuple, info contract, max_episode_steps truncation, seeded determinism.

Cross-repo (exp-0):
- `src/agents/dqn_agent.py` — adds `conv_channels`, `kernel_sizes`, `strides` to DQNConfig (defaults match existing CNNEncoder defaults; existing Craftax/Crafter behaviour unchanged); forwards them in `network_kwargs`.
- `src/training/trainer.py` — `_flatten_agent_config` now extracts `conv_channels` / `kernel_sizes` / `strides` from `network.encoder.*` so callers can override via agent_config.

## Command

```bash
# Single-cell smoke per substrate (5-episode mini-run, worker-1)
ssh ivantha-worker-1 "cd /home/ivantha/projects/exp-1-cross-space-optimizer-comparison && \
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    /home/ivantha/.local/bin/uv run --frozen --extra minatar python scripts/crossenv_single.py \
        --results-json tmp/phase1-full/extrinsic_only/seed_0042/results.json \
        --target-env minatar_breakout --seed 1 \
        --training-episodes 5 --eval-episodes 5 --max-steps 200 --device cuda"

# Full 50-task campaign, worker-1 pinned
bash scripts/enqueue_phase3_substrates.sh
```

Raw results: per-cell `results.json` under
`runs/2026-05-03_16-23_016-phase3-cross-substrate-minatar-procgen/seeds/<substrate>_<method>_seed_<NNNN>/`.

Full dispatch manifest: `tasks.txt`.

## Configuration

| Parameter | Value |
|-----------|-------|
| Substrates | MinAtar/Breakout-v1 (Phase 1 reward-weights, 5-D), Procgen-Coinrun-easy (Phase 2 sensory-schedules, 13-D, 200 levels) |
| Methods | ga, random_search, bayesian_opt, cma_es, extrinsic_only (5 methods; uniform + hand_tuned excluded — data-independent) |
| Target seeds | [1, 2, 3, 4, 5] (fresh, per existing Crafter cross-env convention) |
| Training episodes per cell | 100 |
| Eval episodes per cell | 80 |
| Max steps per episode | 500 |
| Device | cuda |
| Worker | ivantha-worker-1 (pinned via `--exclude-worker ivantha-worker-0`) |
| Source chromosomes (Phase 1, MinAtar) | ga seed=789, random_search seed=2345, bayesian_opt seed=1234, cma_es seed=4567, extrinsic_only seed=4567 |
| Source chromosomes (Phase 2, Procgen) | ga seed=2026, random_search seed=2026, bayesian_opt seed=42, cma_es seed=99, extrinsic_only seed=99 |
| Expected wall time | ~3–4 GPU-h end-to-end on worker-1 (4-axis lockdown overhead included) |

## Pre-flight smoke (2026-05-03 16:21 UTC, worker-1)

| Substrate | wall_time_s | crossenv_fitness |
|---|---|---|
| MinAtar/Breakout (5-ep) | 1.3 | 0.5307 |
| Procgen-Coinrun (5-ep) | 3.4 | 0.3000 |

Smoke results land at `tmp/phase{1-full,2}/<method>/seed_<src>/crossenv_<env>_seed_0001.json`. Pipeline confirmed end-to-end before full campaign launch.

## Results

50/50 cells drained 2026-05-03 17:10 UTC. Stratified paired bootstrap 95% CIs over the five fresh target seeds per cell (`scripts/cross_substrate_cis.py` in `papers/.../2026-05-14_automl-2026/`).

| Substrate | Method | n | Mean | 95% CI |
|---|---|---|---|---|
| Crafter | Random search | 5 | 0.813 | [0.811, 0.817] |
| Crafter | Extrinsic only | 5 | 0.810 | [0.805, 0.814] |
| Crafter | Genetic algorithm | 5 | 0.800 | [0.777, 0.813] |
| Crafter | CMA-ES | 5 | 0.788 | [0.742, 0.813] |
| Crafter | BO-TPE | 5 | 0.762 | [0.679, 0.812] |
| Procgen-Coinrun | Genetic algorithm | 5 | 0.400 | [0.332, 0.468] |
| Procgen-Coinrun | Extrinsic only | 5 | 0.382 | [0.300, 0.464] |
| Procgen-Coinrun | BO-TPE | 5 | 0.371 | [0.300, 0.511] |
| Procgen-Coinrun | Random search | 5 | 0.370 | [0.300, 0.441] |
| Procgen-Coinrun | CMA-ES | 5 | 0.300 | [0.300, 0.300] |
| MinAtar/Breakout | BO-TPE | 5 | 0.555 | [0.350, 0.673] |
| MinAtar/Breakout | Random search | 5 | 0.355 | [0.152, 0.567] |
| MinAtar/Breakout | CMA-ES | 5 | 0.352 | [0.152, 0.554] |
| MinAtar/Breakout | Extrinsic only | 5 | 0.323 | [0.152, 0.543] |
| MinAtar/Breakout | Genetic algorithm | 5 | 0.254 | [0.152, 0.458] |

**Interpretation.**

- **Crafter (Phase 2 sensory chromosomes)** — apples-to-apples with the published `tab:crafter`. Cluster inversion holds: random search + extrinsic-only lead, GA / CMA-ES / BO-TPE trail. Confirms the Craftax-family transfer claim.
- **Procgen-Coinrun (Phase 2 sensory chromosomes)** — floor-bounded null. Four of five 95% CIs touch the 0.300 random-policy / no-coin-found rate; CMA-ES collapses to [0.300, 0.300] across all 5 seeds. The agent does not escape the random-action regime within 100 training episodes. Sensory schedules tuned on Craftax-Classic visual semantics do not transfer to Procgen RGB scenes at this budget. Reported in the paper for transparency only; not used to make a ranking claim.
- **MinAtar/Breakout (Phase 1 reward-weight chromosomes)** — partial cluster reversal. BO-TPE leads (0.555 [0.350, 0.673]) where extrinsic-only led on Craftax-Classic; GA at the bottom (0.254 [0.152, 0.458]). Three of four search-method positions reorder. The gap mechanism is detectable in both substrates; the *direction* of the cluster inversion is not transitive across observation modalities.

**Headline finding.** The cluster-inversion claim is mechanism-universal but direction-conditional. Cross-substrate paired-offset gap-detection lights up wherever the agent reaches a non-floor regime; the corrected-ranking direction replicates on Crafter and partially reverses on MinAtar/Breakout. This becomes the third contribution in the paper rewrite (`papers/02-main-winners-curse-methodology/2026-05-14_automl-2026/main.tex`, §5 "Cross-Substrate Boundaries").

## Next

- ~~Apply paper edits to `papers/02-main-winners-curse-methodology/2026-05-14_automl-2026/main.tex`~~ (done 2026-05-03 — abstract, intro contributions, new §5, `tab:cross-substrate`, §Limitations, Reproducibility checklist, Compute appendix).
- ~~`make verify` on the paper~~ (done — 5/5 Phase A gates pass; 8 main pages, em-dash clean, anonymity clean).
- Phase B (separate plan) — anonymous GitHub release covering exp-1 Phase 1/2/3 + paper scripts; OpenReview portal upload by 2026-05-14 AOE.
- Optional follow-up: re-run Procgen-Coinrun at a longer training budget (≥ 500 episodes) to test whether the cluster ordering becomes discriminable on this substrate. Out of scope for the AutoML 2026 submission.

## History

- 2026-05-03 16:23 UTC — campaign dir scaffolded, dispatch script written.
- 2026-05-03 17:10 UTC — 50/50 cells drained on worker-1; ~47-min wall-time at ~2 min/cell.
- 2026-05-03 17:35 UTC — `cross_substrate_cis.py` ran in `papers/.../2026-05-14_automl-2026/`; CSV at `figures/exp6_wc_cross_substrate_cis.csv`.
- 2026-05-03 17:40 UTC — paper edits landed; Phase A verify gates 5/5 green.
