# Strand B.2 — Emergent soft-mask foveation

Thesis Strand B.2 of *From Sensors to Perception: Prescription, Search, and the Winner's Curse in
Pixel-Based Reinforcement Learning*.

## What this tests

Strand B.1 *prescribed* foveation: a hand-designed Gaussian blur around a discretely chosen
fixation tile. This strand inverts that. It asks whether foveation-like structure — a single peak
with radial falloff — **emerges on its own** under a bandwidth bottleneck, with no spatial prior
anywhere in the loss or the architecture.

The agent emits an 81-dimensional softmax mask over a 9×9 tile grid on the 63×63 Craftax-Classic
observation. The observation becomes a continuous per-tile modulated blur,
`σ(tile) = σ_max · (1 − mask[tile])`: high mask means sharp, low mask means maximally blurred.
Training adds an entropy penalty `−β · H(mask)`, which is the *only* pressure toward peakedness.

There is no REINFORCE here. The Gaussian-pyramid blur path is fully differentiable, so the TD
gradient flows directly into the mask head.

The stake is conceptual: if the mask self-organises into a fovea, that is evidence foveation is
task-optimal rather than a neuroscience-inspired design choice.

## Canonical result

**Negative, and decisively so.**

In [Phase 1](analysis/winners_curse_unified.md#phase-1-mask-comparison), the unmodified `pixel_baseline` reached **68.0%**. Its smallest lead was **20.33 percentage points** over `onehot_center`. Its largest was **36.00 points** over `learned_b1e-3`.

The Phase 2 β-sweep is monotone worse than pixel across all six tested settings: five non-zero
values spanning four orders of magnitude, β ∈ {1e-6, 1e-5, 1e-4, 1e-3, 1e-2}, plus β=0. Phase 3's
winner's-curse reevaluation on the top-3 β values confirms that **no tested β recovers the pixel
baseline**.

Emergent soft-mask foveation does not reproduce Strand B.1's prescribed-fovea point advantage.
Read alongside B.1, the pair motivates a prescription-versus-learnability hypothesis: the
hand-specified geometry produced a small unconfirmed positive in its study, while the learned mask
produced a large negative here. The studies are not matched, so they do not attribute that
difference to prescription itself.

The learned soft mask is also the most expensive transform tested in the programme — roughly 1.5×
to 2× the pixel baseline's cost. A *fixed* mask of the same shape costs about a sixth, so it is
learning the mask that is expensive, not applying one.

## Conditions

- **Phase 1 comparison:** `pixel_baseline`, `onehot_center`, `uniform_mask`, `learned_b1e-5`,
  `learned_b1e-3`.
- **Phase 2 sweep:** β ∈ {0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2}, a five-value log-spaced grid plus the
  β=0 control, for six conditions in total.
- **Phase 3 reevaluation:** top-3 β × paired offsets +10,000 / +20,000 × 3 base seeds, directly
  comparable to Strand B.1's reevaluation table.

`prescribed_fovea_trial9` and `learned_beta_default` appear in the planning document but were not
executed. In particular, this study contains no matched B.1-versus-B.2 arm.

## Layout

- `exp4/sensory/attention_wrapper.py` — `LearnedAttentionWrapper.set_mask()` accepts a continuous
  81-d softmax vector or a discrete one-hot, applying per-tile modulated Gaussian blur via a
  precomputed 5-level pyramid with bilinear interpolation along the level axis.
  `apply_mask_torch(obs_batch, mask_batch)` is the differentiable path the training loop uses.
- `exp4/agents/networks/q_network.py` — `DuelingQNetwork` with a third head producing 81 logits.
- `exp4/agents/dqn_agent.py` — `select_action` returns `(action, mask)`. `_update_network`
  recomputes the mask from raw observations with the online network, applies the differentiable
  blur, then computes Q, so the TD gradient reaches the mask head through the blur.
- `exp4/training/trainer.py` — calls `wrapper.set_mask(mask)` before `env.step`. **Raw, unblurred**
  observations go into the replay buffer; masks are recomputed from raw observations at training
  time.
- `runs/` — per-seed outputs under `runs/<campaign>/seeds/<condition>_seed_<NNNN>/results.json`.

Phase-by-phase execution and exit criteria are in [`PLAN.md`](PLAN.md).

## Running it

```bash
uv sync && uv sync --all-extras

uv run python scripts/quick_test.py    # no-JAX smoke: mask entropy drops, loss non-NaN
uv run pytest tests/ -v

uv run python scripts/run_one.py condition=<cond> seed=<N>
# cond ∈ {pixel_baseline, uniform_mask, onehot_center, learned_b{0, 1e-6 .. 1e-2}}

uv run python scripts/analyze_phase{1,2}.py
```

## Outcome metric

Phase comparisons and the Phase-3 top-three selection use `eval_success_rate`. Average reward and
mask diagnostics are secondary outcomes; this study does not use the A/C composite fitness for
selection or for its headline comparisons.

## Provenance

The thesis audited `exp-4-emergent-foveation` at `deaef49`. This export uses `4119a18` for the corrected Phase 1 comparison. See [provenance](../../PROVENANCE.md).
