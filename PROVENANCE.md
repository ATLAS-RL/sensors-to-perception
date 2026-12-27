# Provenance

This repository is a **curated snapshot**, not a working tree. Each directory below was exported
from a separate study repository at a fixed commit using `git archive`, which yields exactly the
tracked files at that commit — no history, no untracked state.

This file records where every subtree came from, every deliberate deviation from a pristine export,
and what was left out.

`scripts/verify_snapshot.sh` re-derives each subtree from its source and checks that the only
differences are the ones declared here.

## Subtree provenance

| Path in this repository | Source repository | Export commit | Thesis-cited pin | Pin type |
|---|---|---|---|---|
| `experiments/strand-a-reward/exp-0-ga-optimized-reward-weights/` | `exp-0-ga-optimized-reward-weights` | `192d91a` | `192d91a` | audited |
| `experiments/strand-a-reward/exp-1-cross-space-optimizer-comparison/` | `exp-1-cross-space-optimizer-comparison` | `e8f6376` | `e8f6376` | audited |
| `experiments/strand-b1-prescribed/` | `exp-3-foveated-vision` | `a9e7e02` | `b071196` | canonical |
| `experiments/strand-b1-crossenv/` | `exp-3-crafter-crossenv` | `6eabcd2` | `87047a5`, `eca6def` | producing |
| `experiments/strand-b2-emergent/` | `exp-4-emergent-foveation` | `4119a18` | `deaef49` | audited |
| `experiments/strand-b3-sensory/` | `exp-2-progressive-sensory-development` | `3136b23` | `3136b23` | canonical |
| `experiments/strand-b4-cfs/` | `exp-6-cortical-frequency-scaffolding` | `c6e55b7` | `c6e55b7` | audited |
| `experiments/strand-c-coevo/` | `exp-5-reward-sensory-coevolution` | `d9afe6c` | `d9afe6c` | audited |
| `experiments/thread-t-reeval/` | `paired-offset-reevaluation` | `3fca821` | `3fca821` | released |
| `common/` | `atlas-commons` | `8d46079` | — | shared utilities |
| `tools/odysseus/` | `odysseus` | `0c3df22` | — | job dispatcher |
| `analysis/strand-b1/` | `papers` (two files only) | `f33ee1b` | `f33ee1b` | analysis |

**Pin types**, as the thesis defines them. A *producing* pin is recorded in the campaign or
canonical release. An *audited* pin identifies the clean source state the thesis appendix was
checked against — it is not proof that every historical run used that commit. *Canonical*,
*released*, and *analysis* identify a named result-bearing release or analysis state.

### Where the export commit differs from the thesis pin

Six of nine experiment subtrees match their thesis pins. Three use later exports.

**`experiments/strand-b1-prescribed/`** — exported at `a9e7e02`, thesis cites `b071196`. The original export at `d103760` included the package rename to `exp3/`, internal instructions (stripped) and an autopsy document. The updated export includes a documentation rename and the Trial 9 cohort audit. Its manifest joins 285 saved results to resolved gaze settings and recorded arguments. It omits W&B account and machine metadata. Training logic, scores and preregistrations are unchanged.

**`experiments/strand-b1-crossenv/`** — exported at `6eabcd2`, thesis cites `87047a5` and `eca6def`.
The four intervening commits are: the same `src/` → `exp3/` rename, a hatchling packaging migration,
an agent-instructions commit (stripped), and a documentation commit recording the audit-F3
corrected-centre campaign results. **`eca6def` is an ancestor of `87047a5`**, verified, so this
single export covers both pinned arms.

The two B.1 exports use later commits so that every subtree in this release ships the same
`expN/` package-naming convention. A reader trying to run the code benefits from that consistency
more than from byte-matching a commit they cannot fetch anyway.

**`experiments/strand-b2-emergent/`** uses `4119a18` to correct the Phase 1 pixel margins in the unified report and figure. The previous report gave the largest lead as the minimum. The thesis cites `deaef49` and its lower bound of 20 percentage points still holds. The seed results and training code are unchanged.

## Declared patches

Beyond the removals and recovered payload described below, forty-one exported files were modified
after export: eight `pyproject.toml` dependency declarations, nine experiment `README.md` files
rewritten for external readers, four `.gitignore` files narrowed to admit recovered evidence,
seven repository locks regenerated after the dependency rewrites, four historical aggregate
JSON files normalized by removing trailing NUL padding, four Strand C analysis and test files and five B.1 to B.3 trainers with comment-only corrections.
Strand C’s budget regression test, Strand B.4's release lock and the
release-native Strand A umbrella README were added rather than exported. The snapshot verifier
recognises these paths separately and rejects every undeclared difference.

### Why this was necessary

Five experiments declared:

```toml
"atlas-commons @ git+https://github.com/ATLAS-RL/atlas-commons.git@v0.4.0",
```

That repository is **private**. Anyone cloning this release and running `pip install -e .` would hit
an authentication failure. Three more experiments used relative path sources such as
`path = "../atlas-commons"`, which no longer resolve once each experiment sits under a strand
directory.

### The patches

`common/` sits at the repository root. Experiments directly under `experiments/` are two levels
deep; the two Strand A experiments are three levels deep.

| File | Before | After |
|---|---|---|
| `experiments/strand-a-reward/exp-0-ga-optimized-reward-weights/pyproject.toml` | `atlas-commons = { path = "../atlas-commons", editable = true }` | `atlas-commons = { path = "../../../common", editable = true }` |
| `experiments/strand-a-reward/exp-1-cross-space-optimizer-comparison/pyproject.toml` | `atlas-commons = { path = "../atlas-commons", editable = true }` | `atlas-commons = { path = "../../../common", editable = true }` |
| `experiments/strand-c-coevo/pyproject.toml` | `atlas-commons = { path = "../atlas-commons", editable = true }` | `atlas-commons = { path = "../../common", editable = true }` |
| `experiments/strand-c-coevo/pyproject.toml` | `exp-0-ga-optimized-reward-weights = { path = "../exp-0-ga-optimized-reward-weights", editable = true }` | `exp-0-ga-optimized-reward-weights = { path = "../strand-a-reward/exp-0-ga-optimized-reward-weights", editable = true }` |
| `experiments/strand-b1-prescribed/pyproject.toml` | `"atlas-commons @ git+https://github.com/ATLAS-RL/atlas-commons.git@v0.4.0",` | `"atlas-commons>=0.4.0",` plus a `[tool.uv.sources]` entry pointing at `../../common` |
| `experiments/strand-b1-crossenv/pyproject.toml` | same | same |
| `experiments/strand-b2-emergent/pyproject.toml` | same | same |
| `experiments/strand-b3-sensory/pyproject.toml` | same | same |
| `experiments/strand-b4-cfs/pyproject.toml` | same | same |

`exp-1`'s reference to `../exp-0-ga-optimized-reward-weights` was **not** patched. Both Strand A
directories keep their original repository names, so that path resolves natively.

The dependency rewrites made seven exported `uv.lock` files stale and Strand B.4 had no repository
lock. All eight were resolved from the public manifests after rewiring, so every released study now
passes `uv lock --check` without contacting a private repository. These locks describe an
installable release snapshot; campaign-specific `env.lock` files remain the stronger record of what
historical training actually ran.

Four B.3 aggregate files contained a complete JSON object followed by filesystem-block NUL padding.
The release removes only those trailing NUL bytes, leaving the parsed object unchanged, so standard
JSON readers can consume the historical records. Their exact release digests are part of the
declared patch set in `verify_snapshot.sh`.

## Curation

**Removed from every subtree:** `CLAUDE.md` and `AGENTS.md`. These were internal instructions for an
AI coding assistant, addressed to a tool rather than a reader, and referencing repositories that are
not published. Their substantive research content — audit findings, canonical results, superseded
result states — was relocated into the per-experiment `README.md` files. See
[`PRESERVED.md`](PRESERVED.md) for the claim-by-claim mapping.

**Rewritten:** the nine source experiment `README.md` files, which previously linked to the
removed `CLAUDE.md` files and in two cases cited a superseded thesis title. The release-native
`experiments/strand-a-reward/README.md` was added above the two exported Strand A subtrees to
explain their relationship.

**Retained verbatim:** everything else, including the substantive contents of all `runs/` trees,
per-seed results, campaign `run.md` narratives, `PLAN.md` documents, and resolved configurations.
The four byte-normalized JSON files and release-reconstructed repository locks are the explicit
exceptions above.

### Fixed reward provenance

The [B.1 plan](experiments/strand-b1-prescribed/PLAN.md#L49), [B.2 plan](experiments/strand-b2-emergent/PLAN.md#L285) and [B.3 scheduling proposal](experiments/strand-b3-sensory/PLAN3.md#L152) retain their original wording. The five implemented paths match the [hand-tuned defaults](README.md#fixed-rewards-in-b1-to-b3). Strand A records a different vector under `ga_evolved`.

The 27 December correction changes only comments in `exp3/training/trainer.py` in both B.1 trees, `exp4/training/trainer.py` in B.2 and `exp2/{training,distillation}/trainer.py` in B.3. The snapshot verifier pins each file and the revised Strand A pilot and B.3 READMEs by digest. Export commits, executable statements, configurations and results are unchanged.

### Strand C substitution audit

The [budget audit](experiments/strand-c-coevo/README.md#phase-3-budget-audit) updates `scripts/analyze_phase3.py` and adds `tests/test_phase3_factorial.py` within Strand C. The verifier pins both files by digest. The historical export stays at `d9afe6c`, including its trainer, campaign narratives and all recovered records. The new analysis separates one short run and leaves the Top1 full-perception effect unestimated. The compute manifest counts its training cap as 100 steps.

### Strand C interaction audit

The [interaction diagnostics](experiments/strand-c-coevo/README.md#interaction-diagnostics) compare additive and cell fits on both sensory axes. The analysis patch from `d824f01` covers `exp5/analysis/interaction_analysis.py`, `scripts/analyze_phase3.py`, `scripts/analyze_h3_power.py` and `tests/test_interaction_analysis.py`. The verifier pins these files by digest. The Phase 3 report retains the earlier marginal subtraction for comparison. The simulation writes separately from the historical outputs and gives no inference about the optimiser trajectories. The training snapshot and saved evaluations are unchanged.

### Strand C reward quartiles

The [C-H4 audit](experiments/strand-c-coevo/README.md#c-h4-reward-quartiles) reconstructs global and within-regime quartiles from the same Phase 1 records on both sensory axes. The patch from `fb4ad9c` updates the digest pins for `exp5/analysis/interaction_analysis.py`, `scripts/analyze_phase3.py`, `tests/test_interaction_analysis.py`, README and new `tests/test_h4.py`. The historical report under `tmp/phase3-analysis/` remains unchanged.

The follow-up in `a479cd4` counts the contributing trajectories in both search summaries and the plot, separates the substitution study and confines the row shuffle to synthetic outcomes in the simulation script. The verifier pins the updated analysis files and tests listed above, including the additive example and the 40-trajectory check.

## Recovered payload

A `git archive` export carries only files the source repository **tracked**. Four trees that the
thesis cites as evidence were untracked there, so the published snapshot did not contain
them, and `verify_snapshot.sh` passed anyway: it compares the release against that same export, so
it was structurally blind to the omission. They were recovered from the source working trees and
now ship. Each corresponding release `.gitignore` was narrowed accordingly, which accounts for the
four `.gitignore` modifications in the declared patches above.

| Recovered | Files | Was excluded by | Why it is needed |
|---|---|---|---|
| `experiments/strand-b1-prescribed/runs/**/seeds/*/{metadata,results}.json` | 554 | `runs/*/**/seeds/` | Per-seed evidence behind Strand B.1's registered H1 result, and the walked input to its two compute-manifest rows. |
| `experiments/strand-b2-emergent/runs/**/seeds/*/{metadata,results}.json` | 240 | `runs/*/**/seeds/` | Per-seed evidence for Strand B.2 and its compute-manifest row. |
| `experiments/strand-a-reward/exp-1-cross-space-optimizer-comparison/tmp/**/*.json` | 1,699 | `tmp/` | The 254 outer-loop records used by the compute manifest plus 1,445 paired-offset and Crafter records needed to reconstruct the Thread T Strand A rows and aggregation tables. |
| `experiments/strand-b1-prescribed/tmp/phase3/commands.txt` | 1 | `tmp/` | The 30 emitted Phase-3 commands, named by the thesis as part of B.1's surviving reproducibility record. |
| `experiments/strand-c-coevo/tmp/` | 543 | `tmp/` | Per-trial phase records. This study's `runs/` tree carries campaign narratives only, so these are the *sole* input to every reported Strand C table. |

The Strand C recovery was found the same way the first three were, and later: building the thesis
table that maps each reported result table to its producing campaign is what surfaced it. Until
then `experiments/strand-c-coevo/runs/` held seven `run.md` files and nothing else, and
`verify_thesis_inputs.py` passed because it asserted nothing about Strand C. The release had also
been shipping `experiments/strand-c-coevo/scripts/analyze_h3_power.py`, which the thesis cites and
which defaults to `--phase1-dir tmp/phase1`: a script a reader could read but not run. Both are
fixed here, and the coverage script now carries a Strand C entry so the gap cannot silently reopen.

Selection is stated per tree so it is auditable. Two trees were filtered; one deliberately was not:

- **Seed directories** ship `metadata.json`, `results.json`, and `logs/`, matching how every other
  study's seed directories already shipped. Network weights (`checkpoints/`) and local WandB caches
  (`wandb/`) are excluded; for Strand B.1 those account for roughly 211 MB against 18 MB of metrics.
- **exp-1 records** retain the 254 JSON files carrying a `method` in the seven-method Craftax set
  and an integer `n_evaluations`, exactly the filter used by
  `analysis/compute-manifest/build_compute_manifest.py`. The additional 1,445 files are the two
  named reevaluation offsets, four paired-offset sub-seed reads where they exist, and Crafter
  cross-environment results consumed by the Thread T aggregators. Contiguous-offset controls,
  ground-truth probes, plots, and other scratch remain excluded. This selection reproduces both the
  compute manifest and the checked-in 48-cell and 15-row Thread T tables.
- **Strand C phase records ship unfiltered**, and the absence of a filter is the deliberate choice.
  The source tree is 4.5 MB with no weights, caches, or scratch to exclude: 441 JSON records, 12
  Markdown analysis outputs, 9 figures, one campaign log, and 80 symlinks. The Markdown files are
  not incidental. `phase1-analysis/results_table.md` and `phase1-analysis/gap_robustness.md` are
  the direct sources of two reported tables, so a JSON-only filter of the kind applied to exp-1
  would have dropped thesis evidence. The 80 symlinks are same-directory relative links
  (`reevaluation.json` to `reevaluation_off10000.json`, `reevaluation_b.json` to
  `reevaluation_off20000.json`); they encode the two Thread T re-evaluation offsets, resolve inside
  the tree, and point nowhere outside it.

## Regenerated analyses

Four scripts documented by the thesis as regenerating reported artefacts need release-local inputs
and outputs rather than the thesis checkout's sibling paths. Self-contained copies ship here:

| Released copy | Reproduces | Verified |
|---|---|---|
| `analysis/strand-b1/perrung_stats.py` | B.1 statistics, including the registered 36/36 H1 result | 21/21 cross-checked values, no arguments, no GPU |
| `analysis/compute-manifest/build_compute_manifest.py` | The thesis compute-manifest table | All 10 rows, the total, and the Strand A inner-loop cost model, identical to the thesis-root script's output |
| `analysis/transform-overhead/build_transform_overhead.py` | The thesis per-step transform-overhead table | `transform_overhead.csv` byte-identical to the thesis-root script's output; stdout differs only in the written path |
| `analysis/strand-b3/build_transient_trajectory.py` | The B.3 checkpoint-trajectory figure inputs | Three horizon CSVs and their input manifest byte-identical to the thesis copies; `--check` reads only released per-seed records |

`analysis/figure-data/` carries checked-in tabular inputs behind the thesis figures and
evidence-state checks, including the B.1 per-seed comparison data and the final-audit Thread T and
Strand A ledgers named by the appendix.

These analysis paths are release-native adaptations, not additional archived subtrees. The first
three originated in the thesis and paper states recorded in their directories;
`scripts/build_compute_manifest.py` and
`scripts/build_transform_overhead.py` were adapted only to resolve the release's nested experiment
paths, omit the out-of-scope post-thesis row, and write beside their released copies.
The full-precision Thread T candidate ledger is canonical here and mirrored byte-for-byte in the
thesis. The release validator checks the final-audit schemas, cardinalities, canonical row sets,
and recomputes all 80 Strand A candidate rows from the now-released source records.

### Historical documents are frozen

The [B.1 cross-environment correction](experiments/strand-b1-crossenv/README.md#audit-findings) of 26 December 2026 supersedes the Δ-IRIS interpretation in [the June narrative, line 33](experiments/strand-b1-crossenv/runs/2026-06-20_01-40_slice02-crafter-crossenv/run.md#L33). The export remains at `6eabcd2`. That correction affected only the curated README. The later reward annotation is listed separately above.

`runs/*/run.md` and `PLAN.md` files are **contemporaneous records**, left exactly as written. They
therefore contain things a reader should expect and not mistake for errors in the release:

- References to a **superseded thesis title**, *"From Sensors to Perception: Evolving Open-World
  Game Agents with Reinforcement Learning"*, which appears in four `PLAN.md` files. The current
  title is *"From Sensors to Perception: Prescription, Search, and the Winner's Curse in
  Pixel-Based Reinforcement Learning"*.
- References to internal tooling and named GPU workers.
- A small number of links to repositories that are not published, and to the removed `CLAUDE.md`
  files.

Editing these to tidy the links would falsify the audit trail, which is the main reason they are
worth publishing at all. They are left alone deliberately.

## Deliberate exclusions

| Not included | Reason |
|---|---|
| `exp-7-foveated-world-model` | Not a thesis strand. The thesis strand map covers A, B.1–B.4, C, and Thread T. exp-7 appears in the thesis only as a single sentence describing a post-thesis probe that came back negative. |
| `exp-8-tokens-absorb-perception` | Post-thesis work, targeting a future submission. |
| `papers` | Contains unsubmitted manuscripts and submission planning. Two data files were extracted to `analysis/strand-b1/`; the repository itself is not published. |
| `project`, `defense-prep` | Internal planning and private examination preparation. |
| `related-work` | Third-party PDFs. Copyright. |
| The thesis LaTeX source | Out of scope for a code release. |

## Verifying this

```bash
make                               # public coverage + locks + generated-analysis checks
./scripts/verify_snapshot.sh       # faithfulness: release == source + declared deviations
python3 scripts/verify_thesis_inputs.py   # coverage: explicitly enumerated thesis inputs
./scripts/verify_locks.sh          # all public manifests agree with their locks
```

**`verify_snapshot.sh`** re-exports each source repository at the commit listed above, diffs it
against what shipped, and filters out only the deviations declared on this page. Anything else is
reported as an unexpected difference. It additionally compares the recovered payload against the
source *working* tree, by content and by path, since the export cannot see it. It requires access to
the private source repositories, so it is a check the author can run, not a reader.

**`verify_thesis_inputs.py`** asserts that the thesis inputs explicitly enumerated in its coverage
manifests are present at their expected scales, and runs anywhere. It also enforces the schemas,
content digests, and selected values of the final-audit files; parses every tracked JSON payload;
recomputes all 80 Strand A candidate-ledger rows; and checks the sanitized real-XGBoost inputs. It
cannot detect an unenumerated thesis input. The checks answer different questions, which is the
lesson the recovered payload taught: a release can be a perfectly faithful export of its sources
and still be missing evidence if the sources never tracked that evidence. Faithfulness does not
imply coverage.
