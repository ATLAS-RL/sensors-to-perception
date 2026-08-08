# Paired-Offset Reevaluation

Reproduction code for the paper *Paired-Offset Reevaluation: Compute-Efficient Winner's-Curse Correction for Reinforcement-Learning and Tabular Hyperparameter Search* (under review).

This directory contains the vendored DDQN trainer, a GA-winning reward-weight chromosome, the
analysis scripts, cached per-cell catalogue data, and a single-seed candidate-reconstruction smoke
test.

## Thesis release context

This directory is the standalone `paired-offset-reevaluation` paper package embedded at
`experiments/thread-t-reeval/` in the public thesis release. Its 48-cell paper catalogue and
catalogue analyses are preserved unchanged in purpose. The thesis uses a frozen twelve-entry
descriptive slice: five selection families across six realised design spaces, backed by 98
candidate-level rows. The registered four-space/four-family H14 gate was not evaluable as
registered, so the thesis treats the catalogue as post-selection reassessment evidence rather than
as a causal selection-bias correction.

## Quick start: exercise candidate reconstruction

```bash
pip install -e .
python scripts/quick_test.py
```

The script reconstructs the bundled chromosome and trains it on Craftax-Classic at fresh seed 7
by default. Its source score came from a seed-42, 100k-step run, while the default fresh run uses
50k steps. The printed `Delta_paired` is therefore an illustrative unmatched-budget integration
check, not a draw from the canonical paired-offset cell. A fixed seed labels the intended
initialisation but does not make CUDA training bitwise reproducible. Runtime is roughly 10 minutes
on a consumer GPU at the default fresh-run budget. Use the cached check below to verify the actual
catalogue headline without retraining.

For a faster smoke check that does not retrain:

```bash
python -c "import csv; r = next(r for r in csv.DictReader(open('figures/exp6_wc_gap_cis.csv')) if r['phase']=='phase1_reward_5d' and r['method']=='ga'); print(r)"
```

This prints the cached headline row (`gap_mean=+0.0899`) in milliseconds.

## Layout

```
experiments/thread-t-reeval/
├── exp0/                       # Vendored DDQN trainer (~2,800 LOC)
│   ├── agents/                 # DQN agent + replay buffer + CNN/Q networks
│   ├── environments/           # Craftax-Classic Gymnasium wrapper
│   ├── ga/                     # Reward-weight chromosome + FitnessResult dataclass
│   ├── rewards/                # Composite + intrinsic reward components
│   └── training/               # Trainer + evaluator
├── scripts/                    # 26 Python analysis/training scripts + 2 shell helpers
├── figures/                    # 29 cached per-cell catalogue CSVs
├── configs/                    # Agent / reward / task YAMLs (default training settings)
├── data/
│   ├── ga_winner_5d_reward.json  # Legacy 100k source record for the smoke test
│   └── real_xgboost/             # 240 sanitized two-offset catalogue records
├── docs/
│   └── REPRODUCING.md          # Script -> figure/table provenance map
├── pyproject.toml              # Dependencies
├── LICENSE                     # MIT
└── README.md                   # This file
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Dependencies pull in PyTorch, JAX, Craftax, Gymnasium, and OpenCV (training stack) plus numpy/scipy/pandas/matplotlib/rliable/optuna/yahpo-gym (analysis stack). On a consumer GPU machine the install completes in a few minutes; CUDA wheels for torch/jax must match your driver version. CPU-only install works for the analysis stack but training will be substantially slower.

## Reproduction tiers

### Tier 1: run the illustrative retrain (single seed, ~10 min on consumer GPU)

```bash
python scripts/quick_test.py
```

This checks that the bundled record can be reconstructed and freshly trained. It does not
reproduce the canonical n=15 catalogue estimate; see "Quick start" above.

### Tier 2: re-run downstream analyses from cached per-cell data (minutes, no GPU)

Most analysis scripts read cached CSVs in `figures/` and produce paper figures and tables:

```bash
python scripts/predictive_model.py        # M_unit and M_2coef (Section 4)
python scripts/regularity_regression.py   # Empirical regularity fit (Section 4)
python scripts/per_cell_c_stratification.py  # Per-cell coefficients (Table 17)
python scripts/rliable_iqm.py             # rliable IQM (Appendix M)
python scripts/schneider_overtuning.py    # Overtuning measure (Appendix K)
```

Full script-to-figure-and-table map: [`docs/REPRODUCING.md`](docs/REPRODUCING.md).

### Tier 3: re-derive cached CSVs from per-seed JSON results (hours)

The four source trees used by the aggregation scripts are bundled elsewhere in this release under
reader-facing strand names. Create a temporary compatibility root with their original repository
names, then point `ATLAS_ROOT` at it:

```bash
export RELEASE_ROOT="$(cd ../.. && pwd)"
export ATLAS_COMPAT_ROOT="$(mktemp -d)"
ln -s "$RELEASE_ROOT/experiments/strand-a-reward/exp-1-cross-space-optimizer-comparison" "$ATLAS_COMPAT_ROOT/exp-1-cross-space-optimizer-comparison"
ln -s "$RELEASE_ROOT/experiments/strand-b1-prescribed" "$ATLAS_COMPAT_ROOT/exp-3-foveated-vision"
ln -s "$RELEASE_ROOT/experiments/strand-b2-emergent" "$ATLAS_COMPAT_ROOT/exp-4-emergent-foveation"
ln -s "$RELEASE_ROOT/experiments/strand-b4-cfs" "$ATLAS_COMPAT_ROOT/exp-6-cortical-frequency-scaffolding"
export ATLAS_ROOT="$ATLAS_COMPAT_ROOT"
python scripts/bootstrap_gap_cis.py       # Stratified-paired bootstrap CIs per cell
python scripts/cross_substrate_cis.py     # Crafter / Procgen / MinAtar CIs
```

The complete one-click retraining environment is not bundled, but the retained JSON inputs used by
these aggregation scripts are. The sanitized real-XGBoost anchor metrics live under
`data/real_xgboost/`. Both scripts validate every expected cell and sample count before atomically
replacing a cached CSV; `--check` verifies the committed output without writing. Remove
`$ATLAS_COMPAT_ROOT` after use.

### Tier 4: re-run a different cell on a consumer GPU (~10 min per cell)

Pass a compatible winner record with `--chromosome-json path/to/winner.json`. The file must contain
`best_chromosome` and `best_fitness`; interpret the resulting difference only after checking that
record's source budget against the requested fresh-run budget.

## Data

`figures/exp6_wc_*.csv` carries the cached 48-cell catalogue (pixel-RL on Craftax-Classic, surrogate cells on YAHPO LCBench, real-retrain XGBoost anchor on three OpenML datasets). Schema varies per CSV; see column headers and the script that produced each file (mapped in `docs/REPRODUCING.md`).

Per-cell stratified-paired bootstrap 95% CIs (the canonical per-cell gap source) live in `figures/exp6_wc_gap_cis.csv`, keyed on `(phase, method)`.

`data/ga_winner_5d_reward.json` carries the top-1 chromosome from a legacy seed-42, 100k-step
5-D reward-weight GA run: five normalized genes, per-gene scaling configs, the search-phase
fitness (0.8426), and the GA's evolution history. It is the illustrative trainer input, not the
source record for the canonical n=15 catalogue cell.

`data/real_xgboost/` carries the 240 metrics-only reevaluation records needed to reconstruct the
twelve real-XGBoost anchor cells. Hostnames, timestamps, and wall-clock metadata were removed from
the paper workspace records for anonymous release; fitness values, samples, offsets, seeds, and gap
arithmetic are unchanged.

## Citation

Anonymous during review. After acceptance the camera-ready BibTeX entry will be added here.

## License

MIT. See [`LICENSE`](LICENSE).
