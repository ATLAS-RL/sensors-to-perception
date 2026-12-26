# Strand B.1 — Prescribed foveated vision

Thesis Strand B.1 of *From Sensors to Perception: Prescription, Search, and the Winner's Curse in
Pixel-Based Reinforcement Learning*.

## What this tests

A Double DQN with a gaze head over a 9×9 tile grid on the 63×63 Craftax-Classic observation. The
gaze head branches off the 512-dimensional shared CNN features and emits 81 logits; the observation
wrapper applies a radially-ramping Gaussian blur centred on the selected tile, so acuity falls off
away from the fixation point. The gaze loss is REINFORCE weighted by `|TD error|` — attention
supervises itself by going where learning is most informative.

A BO-TPE search over a 4-D fovea hyperparameter space (`fovea_radius`, `base_blur`,
`peripheral_blur`, `gaze_loss_weight`) selects a geometry, and the top-5 candidates are then
re-evaluated on fresh paired seed offsets (+10,000 / +20,000) to correct for the winner's curse.

## Canonical result

**The registered comparison fails its gate.** At the pre-registered n=36 per arm, the selected
prescribed configuration scores **0.591** against a fixed-frame-centre comparator at **0.531** —
a difference of **+6.06 pp**, with Hedges' *g* = 0.365 and a four-test Holm-corrected *p* = 0.399.
That clears neither H1 threshold. The sign test is nominally positive (24/36, p = 0.033).

The retained row order identifies the registered prescribed arm as six selection-conditioned
Phase-3 runs, twelve recheck enlargements and eighteen registered additions. Removing the first six
gives a fully selection-free fresh-30 sensitivity of 0.564, or +3.3 pp (*g* = 0.206, CI [−0.27,
+0.73]). The full later n=126 pool reaches 0.559, a +2.8 pp sensitivity against the same
fixed-frame-centre arm. Its sign test is 75/126 above the fixed-centre median. At equal scale, the
fresh-120 prescribed arm reaches 0.550 against learned gaze at 0.567, reversing the contrast by
−1.7 pp.

Two qualifications matter for reading this number:

- The contrast changes **geometry and gaze source together**, so it does not isolate a geometry
  effect.
- At equal scale the comparison against **learned gaze reverses direction** — see the fresh-120
  contrast in [`../../analysis/strand-b1/`](../../analysis/strand-b1/).

### Trial 9 cohorts

All Trial 9 runs used learned gaze with selected geometry (radius 13.58, base blur 0.442, peripheral blur 4.50). The six Phase 3 runs used weight 0.001410, as recorded in [commands 19 to 24](tmp/phase3/commands.txt#L19). All 120 extensions used 0.001. The registered 36 and later 126 therefore contain 6 + 30 and 6 + 120 runs at the two weights. The fresh 30 and fresh 120 omit the same six. The latter give +1.96 pp against the 36 fixed-centre runs. The separate 120-versus-120 comparison uses 0.001 for both learned-gaze arms (two-sided Mann–Whitney U = 6764.5, p = 0.418). Neither weight nor selection history varies independently in the pooled comparison.

The [manifest](trial9_cohorts.csv) records the script, arguments and resolved weight from each saved configuration alongside its seed, role and final result. Phase 2 search runs enter only the historical nine-run summary. The weight is inactive for fixed centre. Original paths are provenance identifiers. Raw W&B logs and temporary seed trees are outside this release. Each configuration pattern matched exactly one saved file. The June and July registrations retain their original wording, including the incorrect assumption of parity with the six selection runs.

From this directory, with SciPy installed, check the seed grids, weights and 282 analysis scores against the supplement and recompute the contrasts.

```sh
python3 scripts/trial9_cohorts.py --supplement ../../analysis/strand-b1/per_seed_success.csv
```

## Audit findings

Two corrections from the 2026-07-12 code audit. Both were code-only; neither changes the
winner's-curse conclusion.

**F7 — the Phase-2 search objective was not the canonical fitness.** The BO-TPE search optimised
`0.7 * success + 0.3 * normalized_reward`, dropping the efficiency term and double-counting success,
rather than the canonical `0.4 * success + 0.3 * efficiency + 0.3 * normalized_reward` composite
used elsewhere in the thesis. The 48-trial search therefore *ranked* on that variant, and the
ranking cannot be recomputed offline because efficiency was never stored. The code now computes the
canonical fitness and the trainer stores `eval_lengths` and `eval_efficiency`. The winner's-curse
story is unaffected: reevaluation gaps were computed success-against-success throughout.

**F14 — a gap formula drifted in a later refactor.** `run_phase3_reevaluate.py` had acquired a
fitness-minus-success gap formula. The canonical stored results in `tmp/phase3/reeval_results.json`
predate that refactor, and all five stored gaps verify as success-against-success. Code fixed, zero
data impact.

## Caveat for downstream consumers

Phase-2 BO-TPE's *apparent* top-ranked configuration — `fovea_radius=13.53`, `base_blur=0.946`,
`peripheral_blur=5.63`, `gaze_loss_weight=1.1e-3` — **dropped 14 pp under reevaluation and is not
the canonical configuration.** Trial 9 led the fixed reevaluation ensemble and is the configuration
carried into later analyses. Any port of this geometry must use the trial-9 values; using the
apparent #1 reproduces the winner's curse rather than the reported configuration.

## Superseded results — do not reuse

| State | Figure | Why superseded |
|---|---|---|
| n=6 | 72.7%, +19.5 pp | Selection-contaminated; those six seeds were the Phase-3 selection seeds |
| n=9 | 71.3%, historical *g*=+1.39 and Holm *p*=0.011 | Mixed three search-conditioned and six reevaluation seeds; the apparently significant state does not survive the registered enlargement |
| n=18 | 0.640, +10.8 pp | An intermediate way-point before the registered n=36 pool was reached |

The canonical evidence state has been the n=36 pool since 2026-06-20.

## Layout

- `exp3/sensory/foveated_wrapper.py` — `FoveatedObservationWrapper`; `set_gaze(idx)` selects one of
  81 precomputed ring masks, `observation()` applies 5-level discrete Gaussian blur.
- `exp3/design_spaces/fovea.py` — the 4-D continuous HP space; `decode(x ∈ [0,1]⁴) → FoveaHP`.
- `exp3/agents/networks/q_network.py` — `DuelingQNetwork` returning `(q_values, gaze_logits)`.
- `exp3/agents/dqn_agent.py` — `select_action` returns `(action, gaze_idx)`.
- `exp3/training/trainer.py` — the fovea-aware loop; `set_gaze` is called before every `env.step`.
- `exp3/training/runner.py` — multi-seed orchestrator with resumability.
- `configs/` — Hydra configuration tree.
- `runs/` — per-seed campaign outputs under
  `runs/<campaign>/seeds/<condition>_seed_<NNNN>/results.json`.

Phase-by-phase execution and exit criteria are in [`PLAN.md`](PLAN.md).

## Fitness

```
fitness = 0.4 * success_rate + 0.3 * efficiency + 0.3 * normalized_reward
```

This is the current canonical implementation. The executed Phase-2 BO-TPE search instead used the
F7 variant documented above; its fresh-run conclusions are success-rate contrasts.

## Provenance

Source repository `exp-3-foveated-vision` at commit `a9e7e02`; the thesis cites `b071196` as the
canonical pin. See [`../../PROVENANCE.md`](../../PROVENANCE.md) for the delta.
