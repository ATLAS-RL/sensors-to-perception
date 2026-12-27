# Sensors to Perception

Code, configurations, and raw per-seed results behind the MSc thesis *From Sensors to Perception:
Prescription, Search, and the Winner's Curse in Pixel-Based Reinforcement Learning*.

Eight studies ask whether training-time configuration changes — to what an agent sees, or to what it
is rewarded for — reliably improve a pixel-based reinforcement-learning agent. A ninth cross-cutting
thread asks a harder question: **when a search says it found an improvement, does the improvement
survive being measured again?**

## The headline finding

**No configuration intervention tested here established a reliable mean improvement under its
surviving comparison and gate.** Fresh-run reassessment repeatedly reduced selected estimates and
changed illustrative rankings.

That is the result, not a failure to find one. The interesting content is in *how* the positives
dissolved:

- A prescribed foveation geometry looked like +19.5 pp at n=6, +10.8 pp at n=18, and **+6.06 pp at
  the registered n=36 — failing both pre-registered thresholds** (Holm *p* = 0.399). Transferred to
  a second environment, it produced −1.1 pp (*p* = 0.98).
- Reward-weight search lost to **not searching**: a fixed extrinsic-only reward beat every one of
  four black-box optimisers after fresh-run reevaluation, and the four searchers were a statistical
  tie beneath it. The same point ordering appeared under an 18-D joint reward × perception search,
  but the registered matched test was not evaluable and no unmatched contrast survived correction.
- A learned soft-attention mask, given only a bandwidth bottleneck, **did not discover foveation**.
  The unmodified pixel baseline beat every masked condition by at least 20 pp across all six tested
  settings: five non-zero bottleneck strengths spanning four orders of magnitude, plus β=0.
- Two published-looking "floor-lifting" effects turned out to be a **statistical artefact**. The
  statistic correlated a baseline score with a delta computed from that same baseline; its null
  expectation is about −0.71, so the effect was what noise alone produces. Both were retracted, and
  the retractions are documented in place.

## Map: strand → directory

| Strand | Directory | What it varies |
|---|---|---|
| A — Reward design | [`experiments/strand-a-reward/`](experiments/strand-a-reward/) | Intrinsic reward weights, compared across four searchers and three fixed baselines in two design spaces |
| B.1 — Prescribed foveation | [`experiments/strand-b1-prescribed/`](experiments/strand-b1-prescribed/) | Hand-designed foveal blur around a learned gaze point |
| B.1 — Cross-environment | [`experiments/strand-b1-crossenv/`](experiments/strand-b1-crossenv/) | The same geometry, transferred Craftax → Crafter |
| B.2 — Emergent foveation | [`experiments/strand-b2-emergent/`](experiments/strand-b2-emergent/) | A learned soft mask under a bandwidth bottleneck |
| B.3 — Sensory curricula | [`experiments/strand-b3-sensory/`](experiments/strand-b3-sensory/) | Progressive sharpening of degraded early input |
| B.4 — Frequency scaffolding | [`experiments/strand-b4-cfs/`](experiments/strand-b4-cfs/) | DCT band-pass input + receptive-field growth |
| C — Joint search | [`experiments/strand-c-coevo/`](experiments/strand-c-coevo/) | Reward weights and sensory schedules searched jointly in 18-D |
| T — Winner's-curse reevaluation | [`experiments/thread-t-reeval/`](experiments/thread-t-reeval/) | The paired-offset protocol itself, across 5 substrates |

Supporting directories: [`common/`](common/) holds shared utilities (plotting, statistics, run
paths, canonical seed lists); [`tools/odysseus/`](tools/odysseus/) is the job dispatcher that
scheduled the campaigns; [`analysis/strand-b1/`](analysis/strand-b1/) holds the B.1 per-seed data
and the script that recomputes its statistics;
[`analysis/compute-manifest/`](analysis/compute-manifest/) rebuilds the thesis compute table by
walking every study's per-seed and search records;
[`analysis/transform-overhead/`](analysis/transform-overhead/) rebuilds the per-step transform-cost
table; [`analysis/strand-b3/`](analysis/strand-b3/) rebuilds the transient checkpoint trajectories;
and [`analysis/figure-data/`](analysis/figure-data/) holds checked-in tabular inputs behind figures
and evidence-state checks. [`scripts/`](scripts/) carries complementary release validators:
`verify_snapshot.sh` checks source-export faithfulness, `verify_thesis_inputs.py` checks the thesis
inputs explicitly enumerated in its coverage manifests, and `verify_locks.sh` checks that every
released lock matches its public dependency manifest. The default `make` target runs the public
coverage, lock, and generated-analysis gates.

Every experiment directory has its own `README.md` with that study's canonical result, audit
findings, and superseded states.

## Training rewards in Strands A and C

Search and fresh reassessment use the same reward rule. The drivers omit `reward_config`, so the evaluators pass `{}` to the [trainer](experiments/strand-a-reward/exp-0-ga-optimized-reward-weights/exp0/training/trainer.py). Its [reward factory](experiments/strand-a-reward/exp-0-ga-optimized-reward-weights/exp0/rewards/composite.py) sets `normalize_total=False` and `clip_range=None`. Replay receives the environment reward plus the weighted intrinsic signals unchanged, even after the first 11 entries. The sigmoid applied to mean extrinsic return belongs to fitness scoring.

| Path | Effective weights |
|---|---|
| [A.1 reward search and reassessment](experiments/strand-a-reward/exp-1-cross-space-optimizer-comparison/scripts/) | The five genes or fixed baseline set the weights. Extrinsic Only sets all five to zero. |
| [A.2 sensory search and reassessment](experiments/strand-a-reward/exp-1-cross-space-optimizer-comparison/exp1/evaluation/sensory.py) | Every schedule uses Extrinsic Only. The 13 genes affect observations. |
| [C joint search, reassessment and fixed substitutions](experiments/strand-c-coevo/scripts/) | The first five of 18 coordinates set the weights. Extrinsic Only zeros those five. |

The [module factory](experiments/strand-a-reward/exp-0-ga-optimized-reward-weights/exp0/rewards/intrinsic.py) still computes curiosity, count-based exploration, skill completion, death penalty and action entropy at zero weight. Only nonzero weights can affect the sum. Curiosity normalizes and clips its input to ±5. It returns raw prediction error until the first predictor update, then standardizes the error using running moments of buffered losses and clips it to ±5 **before** weighting.

For reproduction, keep both total transformations off. Loading the GA substrate's [reward YAML](experiments/strand-a-reward/exp-0-ga-optimized-reward-weights/configs/reward/intrinsic.yaml) would enable running standardization and ±10 clipping. The separate [Thread T example](experiments/thread-t-reeval/scripts/quick_test.py) explicitly loads [those settings](experiments/thread-t-reeval/configs/reward_intrinsic.yaml). B.1 through B.3 also read their own reward configurations. For a new protocol, record component scaling, `normalization.enabled` and `normalization.clip_range` separately. A supplied clip range applies independently of the enabled flag.

Run the [CPU check](scripts/check_reward_paths.py) from the release root. It uses the released drivers and reward factories with a synthetic environment and a mock agent. At a simulated post-update error of 100, curiosity contributes 5 × 2. With an environment reward of 25, replay receives 35 on the twelfth reward computation, or 25 with zero intrinsic weights. No training or saved results are needed.

```bash
uv run --project experiments/strand-c-coevo --locked python -B scripts/check_reward_paths.py
```

## Fixed rewards in B.1 to B.3

All five training paths use the [`hand_tuned` control](experiments/strand-a-reward/exp-0-ga-optimized-reward-weights/exp0/baselines/fixed_weights.py), which matches the [`RewardWeights` defaults](experiments/strand-a-reward/exp-0-ga-optimized-reward-weights/exp0/rewards/composite.py). The coefficients are **1 for curiosity, 0.5 for exploration, 2 for skill completion, 5 for the death penalty and 0.05 for action entropy**. The GA attribution in the [original plans](PROVENANCE.md#fixed-reward-provenance) was incorrect.

| Path | Fixed weights | Standardize total | Clip total |
| --- | --- | --- | --- |
| [B.1 Craftax](experiments/strand-b1-prescribed/exp3/training/trainer.py) | `hand_tuned` | Yes | ±10 |
| [B.1 Crafter](experiments/strand-b1-crossenv/exp3/training/trainer.py) | `hand_tuned` | Yes | ±10 |
| [B.2 soft mask](experiments/strand-b2-emergent/exp4/training/trainer.py) | `hand_tuned` | Yes | ±10 |
| [B.3 developmental schedule](experiments/strand-b3-sensory/exp2/training/trainer.py) | `hand_tuned` | Yes | ±10 |
| [B.3 teacher and student](experiments/strand-b3-sensory/exp2/distillation/trainer.py) | `hand_tuned` | Yes | ±10 |

Each study loads its own `configs/reward/intrinsic.yaml`. Curiosity clips normalized inputs to ±5 and returns raw error until its first predictor update. Thereafter it standardizes the error and clips it to ±5 before weighting. The [composite](experiments/strand-b1-prescribed/exp3/rewards/composite.py) adds weighted signals to the environment reward. Running standardization begins on computation 12. Clipping applies from computation 1, after any standardization.

The [CPU check](scripts/check_perception_rewards.py) constructs each reward with the study defaults and checks the two [A.1 fixed controls](experiments/strand-a-reward/exp-1-cross-space-optimizer-comparison/tmp/phase1-full). For each of ten labels it averages success at +10,000 and +20,000. A.1 averaged 97.75% for Extrinsic Only and 53.125% for Hand-tuned. Both A.1 controls used unstandardized, unclipped totals. Differences in reward processing, learner settings and sensor inputs prevent using the A.1 gap to estimate an effect in B.

```bash
uv run --project experiments/strand-a-reward/exp-0-ga-optimized-reward-weights --locked python -B scripts/check_perception_rewards.py
```

## Reproduction tiers

**Tier 1 — recompute the B.1 statistics from cached data.** Minutes, no GPU.

```bash
cd analysis/strand-b1 && python3 perrung_stats.py
```

Recomputes the registered 36/36 H1 result, the n=126 sensitivity, the fresh-120
prescribed-versus-learned contrast, and the sign tests, cross-checking all 21 values against the
shipped evidence ledger.

**Tier 1b — rebuild the thesis compute manifest.** Seconds, no GPU.

```bash
cd analysis/compute-manifest && python3 build_compute_manifest.py
```

Walks the per-seed trees and outer-loop search records across every study and reprints the current
thesis compute-manifest table: all ten rows, the total, and the Strand A inner-loop cost model.

The B.1 phase row estimates 457 cumulative compute-hours for 218 runs. The [individual budgets](experiments/strand-b1-prescribed/PLAN.md#phase-breakdown) add to 446 hours before the plan rounds to 450. At the planned half-hour per reassessment, the [30 commands](experiments/strand-b1-prescribed/tmp/phase3/commands.txt) replace the planned 20 and the May recheck adds 12. The separate power and Crafter rows use recorded timings.

**Tier 1c — rebuild the transform-overhead table.** Seconds, no GPU.

```bash
cd analysis/transform-overhead && python3 build_transform_overhead.py
```

Measures the per-step wall-clock cost of each perception transform from the same per-seed records,
grouped by worker so the two machines' different clocks are never pooled, and reprints the thesis
transform-overhead table.

**Tier 1d — rebuild the B.3 transient checkpoint trajectories.** Seconds, no GPU.

```bash
cd analysis/strand-b3 && python3 build_transient_trajectory.py --check
```

Recomputes the paired treatment-minus-baseline trajectory at every retained checkpoint for the
25k, 50k, and 100k confirmation horizons and verifies the three checked-in CSVs plus their source
manifest.

**Tier 2 — one headline retrain.** About 10 minutes on a consumer GPU.

```bash
cd experiments/thread-t-reeval && pip install -e . && python scripts/quick_test.py
```

Reconstructs a legacy seed-42, 100k-step GA winner and trains it at fresh seed 7 for 50k steps by
default. The printed gap is an illustrative unmatched-budget integration check, not one draw from
the canonical n=15 paired-offset catalogue cell.

**Tier 3 — full retraining.** The source trees and retained campaign records are bundled, but a
one-click rerun of the complete programme is not. The manifest accounts for about 1,702 cumulative compute-hours across two RTX 3090 workers. It combines recorded job times with estimates for mixed CPU and GPU work.

Most studies retain resolved configurations, lockfiles, and per-seed
metadata in `runs/`. Strand A's cross-space study instead retains its outer-loop records under
`tmp/`, and Strand C combines campaign narratives in `runs/` with its complete per-trial records
under `tmp/`. [`PROVENANCE.md`](PROVENANCE.md) maps each exception. Thread T's README gives the
compatibility mapping needed by its aggregation scripts; the retained inputs now reproduce all 48
catalogue rows and all 15 cross-substrate rows, and the scripts refuse partial replacement.

The release-wide public gate is:

```bash
make
```

## Installing

Each experiment installs independently from its own directory:

```bash
cd experiments/strand-b1-prescribed
uv sync --frozen --all-extras
```

`uv` reads each experiment's `[tool.uv.sources]` table and resolves `atlas-commons` to the in-repo
[`common/`](common/) tree, so no external or private dependency is needed. Plain
`pip install -e .` does not read that table; a pip-only installation must install the appropriate
in-repo sibling dependencies first. Training requires PyTorch and a CUDA-matched JAX for the
Craftax backend; the analysis layer runs CPU-only.

## What is here, and what is not

This is a curated snapshot assembled from nine study repositories at fixed commits, plus
the pinned shared-utilities and dispatcher and the release-native analysis adaptations listed in
[`PROVENANCE.md`](PROVENANCE.md). It includes all surviving raw per-seed records and documents the
historical campaigns that retained only summary or results-only forms. Several thesis tables are computed directly from those records.

It excludes post-thesis work, unsubmitted manuscripts, and third-party PDFs.

Three things worth knowing before reading:

1. **Historical documents are frozen.** `runs/*/run.md` campaign narratives and `PLAN.md` documents
   are contemporaneous records, left exactly as written. Some cite an earlier working title for the
   thesis, name internal GPU workers, or link to repositories that are not published. Tidying them
   would falsify the audit trail.
2. **The unflattering material was kept on purpose.** Retracted statistics, superseded result
   states, and a search that optimised the wrong objective are documented in the relevant
   `README.md` rather than quietly dropped.
3. **Some evidence was recovered after the first publish.** Four trees the thesis cites had been
   left untracked in their development repositories, so the initial snapshot silently omitted
   them. They include 277 per-seed metric pairs behind Strand B.1's registered result and Strand
   C's per-trial phase records, the sole input to every reported Strand C table. They ship now, and
   `scripts/verify_thesis_inputs.py` now guards the recovered paths explicitly listed in its
   coverage manifests; additions still require the manifests to be updated. See
   [`PROVENANCE.md`](PROVENANCE.md) under "Recovered payload".

Full detail: [`PROVENANCE.md`](PROVENANCE.md) for sources, commits, and every declared patch;
[`PRESERVED.md`](PRESERVED.md) for the claim-by-claim record of what was relocated and where.

## Licence

MIT. See [`LICENSE`](LICENSE).
