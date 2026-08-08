# Reproducing the Paper

This document maps every script in `scripts/` to the paper artefact it produces.

## Conventions

- **Reads (cached)**: script consumes cached CSVs from `figures/`. Runs without upstream code or per-seed JSONs.
- **Reads (upstream)**: script consumes per-seed JSONs from upstream experiment repositories. Requires `ATLAS_ROOT` set to a workspace clone of the upstream repos.
- **Writes**: output CSV path inside `figures/`.
- **Used in**: paper section / figure / table the artefact appears in.

## Section 3: Catalogue (the 48-cell selection-bias map)

| Script | Reads | Writes | Used in |
|---|---|---|---|
| `bootstrap_gap_cis.py` | upstream (exp-1, exp-3, exp-4, exp-6) + packaged real-XGBoost metrics | `exp6_wc_gap_cis.csv` | Table 1, Figure 1 |
| `bootstrap_c_family_cis.py` | cached `exp6_wc_snr.csv` + `exp6_wc_gap_cis.csv` (via `predictive_model.load_data`) | `exp6_wc_c_family_bootstrap_cis.csv` | Table 3 (selection-pressure CIs) |
| `aggregate_rbv2_xgboost.py` | upstream `rbv2_xgboost` surrogate | `exp6_wc_rbv2_xgboost_cells.csv` | Appendix sigma-sweep / surrogate calibration (instance 16); NOT the Table 1 YAHPO rows, which come from `bootstrap_gap_cis.py` (`phase = yahpo_lcbench_8d`) |
| `run_rbv2_xgboost_cell.py` | YAHPO surrogate | per-seed JSONs | Generates upstream YAHPO data |
| `run_real_xgboost_cell.py` | OpenML datasets | per-seed JSONs | Generates upstream real-retrain data |
| `run_real_xgboost_panel.sh` | wrapper | n/a | Drives `run_real_xgboost_cell.py` per OpenML dataset |
| `realretrain_summary.py` | cached `exp6_wc_gap_cis.csv` (`real_xgboost_anchor` rows) + `exp6_wc_c_per_cell.csv` (`tabular-real` rows) | nothing (prints LaTeX-ready rows to stdout) | Table 1 (anchor rows) |
| `snr_proxy.py` | upstream + cached | `exp6_wc_snr.csv` | Section 3 SNR partial-out |

## Section 4: Predictive form (M_unit, M_2coef, regularity regression)

| Script | Reads | Writes | Used in |
|---|---|---|---|
| `predictive_model.py` | cached `exp6_wc_snr.csv` + `exp6_wc_gap_cis.csv` | `exp6_wc_predictive_fit.csv`, `exp6_wc_predictive_fit_2coef.csv` | Section 4, Table 4, Appendix N |
| `regularity_regression.py` | cached catalogue | `exp6_wc_regularity_fit.csv` | Regularity 1 (gap ~ dim + log(SNR)) |
| `paradigm_collinearity.py` | cached `exp6_wc_predicted_vs_observed.csv` | `exp6_wc_paradigm_dummy.csv` | Regularity 1 (paradigm-collinearity / dummy check) |
| `per_cell_c_stratification.py` | cached catalogue | `exp6_wc_c_per_cell.csv`, `exp6_wc_c_per_cell_summary.csv` | Section 4, Table 5 |
| `psi_bridge.py` | cached + analytic | `exp6_wc_psi_bridge.csv` | Section 4 (PSI analogue) |

## Section 5: Cross-substrate audits (Crafter, Procgen, MinAtar)

| Script | Reads | Writes | Used in |
|---|---|---|---|
| `crafter_cis.py` | upstream Crafter runs | `exp6_wc_crafter_cis.csv` | Section 5 (Crafter) |
| `crafter_minatar_pairwise.py` | cached crafter + minatar | `exp6_wc_crafter_pairwise.csv`, `exp6_wc_minatar_pairwise.csv` | Section 5 retraction stories |
| `procgen_pairwise.py` | upstream Procgen runs | `exp6_wc_procgen_pairwise.csv` | Section 5 (Procgen retraction) |
| `cross_substrate_cis.py` | upstream | `exp6_wc_cross_substrate_cis.csv` | Section 5 |

## Section 6: Comparison with related protocols

| Script | Reads | Writes | Used in |
|---|---|---|---|
| `rliable_iqm.py` | upstream phase1_reward_5d | `exp6_wc_iqm_vs_paired.csv` | Section 6.1, Appendix M |
| `schneider_overtuning.py` | upstream YAHPO 167190 | `exp6_wc_schneider_ott.csv` | Section 6.1, Appendix L |

## Section 7: Sample-size guide

| Script | Reads | Writes | Used in |
|---|---|---|---|
| `k_offset_se.py` | upstream | `exp6_wc_k_offset_se.csv` | Section 7 (SE vs k-offset) |
| `cross_offset_correlation.py` | upstream | `exp6_wc_cross_offset_r.csv` | Section 7 (cross-offset r) |
| `post_fitness_cis.py` | upstream | `exp6_wc_post_fitness_cis.csv` | Section 7 |

## Appendices

| Script | Reads | Writes | Used in |
|---|---|---|---|
| `run_sigma_sweep.py` | YAHPO rbv2_xgboost | `exp6_wc_sigma_sweep.csv` | Appendix R (sigma-noise calibration boundary) |

## Vendored helper

`scripts/analyze_phase1.py` is a lightly-modified vendored copy of the upstream `analyze_phase1` helpers used by four CIs scripts (`bootstrap_ci`, `METHODS_ORDER`). Vendored to keep this release self-contained without requiring the upstream repository.

## Deprecated artefacts

`figures/exp6_wc_catalogue.csv` (removed) was a vestigial `label,gap,dim,family` summary table. It is **not** read by any script in `scripts/`; the headline pipeline (`bootstrap_gap_cis.py`, `predictive_model.py`, `bootstrap_c_family_cis.py`, `regularity_regression.py`) joins `exp6_wc_snr.csv` and `exp6_wc_gap_cis.csv` directly on `(phase, method)` keys. Its GA-reward entry (0.096) was also stale relative to the canonical `exp6_wc_gap_cis.csv` (GA-reward 0.0899), so it was deleted to avoid a misleading second source of truth. Use `exp6_wc_gap_cis.csv` for per-cell gaps.

## Quick verification

`scripts/quick_test.py` re-trains a fresh DDQN agent with the GA-winner reward weights from
`data/ga_winner_5d_reward.json` on Craftax-Classic at one fresh seed (default `--seed 7`), then
prints `Delta_paired = search_phase_fitness - reeval_fitness`. The bundled source score used 100k
steps and the fresh run defaults to 50k, so this is an unmatched-budget candidate-reconstruction
smoke test, not one observation from the canonical n=15 paired-offset cell. Pass another compatible
record with `--chromosome-json`.

The two catalogue aggregation scripts enforce the complete expected cell set and sample counts
before replacing their output. Use `--check` to compare regenerated content with the committed CSV
without writing; a missing upstream directory or partial result set exits non-zero and leaves the
cached artefact untouched.

For a millisecond bundle-integrity check (no torch/JAX install needed), read the cached headline row directly:

```bash
python -c "import csv; r = next(r for r in csv.DictReader(open('figures/exp6_wc_gap_cis.csv')) if r['phase']=='phase1_reward_5d' and r['method']=='ga'); print(r)"
```

## Vendored DDQN trainer (`exp0/`)

The `exp0/` package vendors the minimum DDQN training stack needed by `quick_test.py`: agent (`exp0/agents/`), Craftax-Classic Gymnasium wrapper (`exp0/environments/`), composite + intrinsic rewards (`exp0/rewards/`), trainer + evaluator (`exp0/training/`), and the GA chromosome dataclass plus the extracted `FitnessResult` type (`exp0/ga/`). Full GA evolution machinery, baseline optimizers, parallel evaluator, and analysis utilities are intentionally NOT vendored; the upstream repository is the source of truth for those.
