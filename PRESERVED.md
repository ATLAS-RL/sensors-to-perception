# Preserved substance

Each experiment directory in this release originally carried a `CLAUDE.md` — an internal working
document written as instructions for an AI coding assistant. Those files were removed before
publication: they are addressed to a tool rather than a reader, and they link to repositories that
are not published.

Removing them would have discarded real research-integrity material, so the substantive content was
relocated rather than deleted. This file maps every relocated claim to its new home, so the move is
auditable.

The scope is the `CLAUDE.md` content present at each source commit recorded in `PROVENANCE.md`.
Public READMEs also incorporate later thesis-audit corrections; those additions are canonical but
are not presented here as claims relocated from an earlier file.

The [December correction to the B.1 cross-environment comparison](experiments/strand-b1-crossenv/README.md#audit-findings) is one such later addition. It withdraws only the supporting Δ-IRIS interpretation in the frozen June narrative.

The [Strand A sampling correction](experiments/strand-a-reward/exp-1-cross-space-optimizer-comparison/README.md#random-search-and-the-uniform-control) distinguishes the clipped Gaussian proposals in both phases from the fixed Uniform control. The [substrate note](experiments/strand-a-reward/exp-0-ga-optimized-reward-weights/README.md#random-search) records the discrepancy with the original plan and frozen docstring.

## Why this matters

Most of what was carried across is **unflattering**: retracted statistics, superseded result states,
audit findings that weakened a headline, a search that optimised the wrong objective. That is the
point. A release that quietly dropped these would present a cleaner record than the research
actually supports.

The [Trial 9 cohort audit](experiments/strand-b1-prescribed/README.md#trial-9-cohorts) corrects the earlier assumption of a common gaze-loss weight. The B.1 entries below refer to the original export before the source instruction file was renamed.

## Mapping

| Source file (removed) | Claim preserved | Now lives in |
|---|---|---|
| `exp-3-foveated-vision/CLAUDE.md` | Canonical n=36 evidence state: 0.591 vs 0.531, +6.06 pp, *g*=0.365, Holm *p*=0.399, fails both H1 thresholds | `experiments/strand-b1-prescribed/README.md` § Canonical result |
| `exp-3-foveated-vision/CLAUDE.md` | Fresh-30 selection-free sensitivity: 0.564, +3.3 pp, *g*=0.206, CI [−0.27, +0.73] | `experiments/strand-b1-prescribed/README.md` § Canonical result |
| `exp-3-foveated-vision/CLAUDE.md` | Audit F7: Phase-2 BO objective was `0.7·success + 0.3·norm_reward`, not the canonical composite; ranking not recomputable offline | `experiments/strand-b1-prescribed/README.md` § Audit findings |
| `exp-3-foveated-vision/CLAUDE.md` | Audit F14: fitness-minus-success gap formula from a later refactor; zero data impact | `experiments/strand-b1-prescribed/README.md` § Audit findings |
| `exp-3-foveated-vision/CLAUDE.md` | Trial 9 led the fixed reevaluation ensemble and is the canonical configuration; Phase-2's apparent #1 dropped 14 pp under reeval | `experiments/strand-b1-prescribed/README.md` § Caveat for downstream consumers |
| `exp-3-foveated-vision/CLAUDE.md` | Superseded states marked never-reuse: n=6 (72.7%, +19.5 pp), n=18 (0.640, +10.8 pp) | `experiments/strand-b1-prescribed/README.md` § Superseded results |
| `exp-3-crafter-crossenv/CLAUDE.md` | Audit F3: centre tile was 32 (left edge), corrected to 36 | `experiments/strand-b1-crossenv/README.md` § Audit findings |
| `exp-3-crafter-crossenv/CLAUDE.md` | Corrected canonical headline: 0.415 vs 0.425, −1.1 pp, *g*=−0.05, Wilcoxon *p*=0.98, n=15 | `experiments/strand-b1-crossenv/README.md` § Canonical result |
| `exp-3-crafter-crossenv/CLAUDE.md` | Mis-centred and true-centre baselines indistinguishable (−3.6 pp, *p*=0.44) | `experiments/strand-b1-crossenv/README.md` § Canonical result |
| `exp-3-crafter-crossenv/CLAUDE.md` | The `crafter_fovea_hp()` default-values trap | `experiments/strand-b1-crossenv/README.md` § Arms |
| `exp-3-crafter-crossenv/CLAUDE.md` | Env-seam adapter contract and uint8→float32 normalisation rationale | `experiments/strand-b1-crossenv/README.md` § The environment seam |
| `exp-2-progressive-sensory-development/CLAUDE.md` | Registered Plan 5 variance test failed at ten pairs (Pitman–Morgan *p*=0.0905) | `experiments/strand-b3-sensory/README.md` § Canonical result |
| `exp-2-progressive-sensory-development/CLAUDE.md` | Unplanned 25-pair continuation: SD ratio 0.627, *p*=0.0294, bootstrap [0.4511, 0.8880]; capacity-confounded | `experiments/strand-b3-sensory/README.md` § Canonical result |
| `exp-2-progressive-sensory-development/CLAUDE.md` | Plan-3/4 floor-lifting retraction; uncoupled *r* values (+0.448 ns, −0.185 ns) | `experiments/strand-b3-sensory/README.md` § Retracted analysis |
| `exp-2-progressive-sensory-development/CLAUDE.md` | GA provenance: runs 007/009 exploratory, did not match full perception | `experiments/strand-b3-sensory/README.md` § GA provenance |
| `exp-2-progressive-sensory-development/CLAUDE.md` | `aux_w*` + CUDA + Craftax deadlock, and the resulting treatment/device coupling | `experiments/strand-b3-sensory/README.md` § Running it |
| `exp-6-cortical-frequency-scaffolding/CLAUDE.md` | Pre-registered gate not met: `cfs_coupled` *g*=−0.492 | `experiments/strand-b4-cfs/README.md` § Canonical result |
| `exp-6-cortical-frequency-scaffolding/CLAUDE.md` | Phase 6: static ρ=2.5 has a 0.00 pp point difference; the exploratory direct contrast cannot attribute the scheduled arm's point difference to growth | `experiments/strand-b4-cfs/README.md` § Canonical result |
| `exp-6-cortical-frequency-scaffolding/CLAUDE.md` | Audit F2 floor-lifting retraction, with the corrected uncoupled *r* table | `experiments/strand-b4-cfs/README.md` § Retracted analysis |
| `exp-6-cortical-frequency-scaffolding/CLAUDE.md` | Phase 6 "dissociation" claim retracted | `experiments/strand-b4-cfs/README.md` § Retracted analysis |
| `exp-6-cortical-frequency-scaffolding/CLAUDE.md` | Stale `phase4_wc_catalogue.json` Panel C (0.039 vs canonical +0.096) | `experiments/strand-b4-cfs/README.md` § Known stale artefact |
| `exp-6-cortical-frequency-scaffolding/CLAUDE.md` | DCT-replaces-blur branch exclusivity rule | `experiments/strand-b4-cfs/README.md` § Conventions |
| `exp-4-emergent-foveation/CLAUDE.md` | Negative headline: pixel_baseline 68.0% beats every masked condition by ≥20 pp; no tested β recovers it | `experiments/strand-b2-emergent/README.md` § Canonical result |
| `exp-1-cross-space-optimizer-comparison/CLAUDE.md` | Phase 1 pair-averaged ranking and Holm results | `experiments/strand-a-reward/exp-1-cross-space-optimizer-comparison/README.md` § Canonical result |
| `exp-1-cross-space-optimizer-comparison/CLAUDE.md` | Audit F11/F12: pre-audit headline superseded; use balanced n=10 | `experiments/strand-a-reward/exp-1-cross-space-optimizer-comparison/README.md` § Audit findings |
| `exp-1-cross-space-optimizer-comparison/CLAUDE.md` | Phase 2 directional-not-certified status; H2 not supported | `experiments/strand-a-reward/exp-1-cross-space-optimizer-comparison/README.md` § Canonical result |
| `exp-1-cross-space-optimizer-comparison/CLAUDE.md` | Reeval noise model: 5.3 pp mean / 34 pp max fixed-seed spread; ~12% collapse rate; coverage headline retracted | `experiments/strand-a-reward/exp-1-cross-space-optimizer-comparison/README.md` § The reevaluation noise model |
| `exp-0-ga-optimized-reward-weights/CLAUDE.md` | Closed-substrate status and dependency-supplier role | `experiments/strand-a-reward/exp-0-ga-optimized-reward-weights/README.md` § Status |
| `exp-5-reward-sensory-coevolution/CLAUDE.md` | Historical paired ranking and H1 verdict, now withdrawn because repeated labels did not define common random blocks | `experiments/strand-c-coevo/README.md` § Superseded / withdrawn |
| `exp-5-reward-sensory-coevolution/CLAUDE.md` | Audit F15: descriptive H3/H4 values survive, but row-permutation inference and the power curve are retired because trajectories are the independent units | `experiments/strand-c-coevo/README.md` § Interaction diagnostics |
| `exp-5-reward-sensory-coevolution/CLAUDE.md` | Executed B=80 protocol differs from the planned B=150 | `experiments/strand-c-coevo/README.md` § Executed budget differs from plan |
| `atlas-commons/CLAUDE.md` | Scope boundary: shared infrastructure only, no experiment-specific code | `common/README.md` (pre-existing, unchanged) |
| `paired-offset-reevaluation/CLAUDE.md` | Headline paired-offset result and reproduction-package role | `experiments/thread-t-reeval/README.md` § Quick start and § Thesis release context |

## Not carried across

Deliberately dropped, as they describe a working environment that is not part of the release:

- Dispatch recipes naming the private GPU workers (`odysseus enqueue-seeds …`, worker-pinning
  configuration, `--exclude-worker` flags).
- Dashboard-progress and resume-sentinel contract descriptions, which document an internal job
  dispatcher rather than the experiments.
- Cross-references to unpublished sibling repositories (`../papers/`, `../project/`).
- Release and versioning procedure for the shared utilities package.
- Internal Thread T paper-submission scheduling and private-workspace dispatch notes.

The dispatcher itself is vendored at [`tools/odysseus/`](tools/odysseus/) for anyone who wants to
see how campaigns were scheduled.
