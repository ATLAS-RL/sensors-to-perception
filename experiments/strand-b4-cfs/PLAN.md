# exp-6-cortical-frequency-scaffolding — PLAN

**Status:** scaffolding in progress.

## Context

Parts 2–3 tested blur/resolution/FOV/colour curricula (pixel-side, spatial-domain) and returned null mean effects with a strong **floor-lifting** distributional signature ($r \approx -0.6$ to $-0.73$). Part 5 tested a *learned* soft-mask attention with a bandwidth bottleneck and failed. Across the 2023–2026 literature, every DRL sensory curriculum lives in the pixel/spatial domain. Nobody has:

- scheduled receptive field / kernel / dilation as a curriculum in DRL;
- applied discrete frequency-band (DCT / wavelet) input curricula in DRL;
- coupled input-side frequency scheduling with network-side RF scheduling on a shared schedule.

exp-6 fills all three gaps in one coherent experiment, grounded in **cortical** (not retinal) visual development.

## Hypotheses (pre-registered, falsifiable)

- **H1 — Coupled CFS beats pixel baseline.** `cfs_coupled` produces mean-effect Hedges' g ≥ 0.3 over `pixel_baseline` at $n=30$, Holm-corrected $p<0.05$ (one-sided, 5 comparisons against baseline). *Falsified if:* null mean effect at $n=30$.
- **H2 — Network-side curriculum contributes.** `cfs_net` produces a non-trivial signal distinct from `cfs_input`: either $|g(\text{coupled}, \text{input})| \ge 0.2$ or $r(\text{baseline}, \Delta_{\text{net}}) < -0.5$. *Falsified if:* `cfs_net` is indistinguishable from `pixel_baseline` and exhibits no floor-lifting.
- **H3 — Floor-lifting is universal across regularisers.** All five non-identity conditions (`blur`, `cbs`, `cfs_input`, `cfs_net`, `cfs_coupled`) show $r(\text{baseline}, \Delta) < -0.5$. *Falsified if:* $\ge 2$ conditions have $r > -0.3$.
- **H4 — Winner's-curse generalises to the 4-D CFS-HP design space.** Phase 2 top-1 is NOT the Phase 3 post-reeval rank-1 (thesis-wide WC pattern). Mean pair-averaged gap across top-5 $\ge 5$ pp. *Falsified if:* mean gap $< 2$ pp AND rank-1 survives.
- **H5 — Wrong-domain hypothesis.** `cfs_input` dominates `blur_baseline` at $n=30$ with $|g| \ge 0.3$. *Falsified if:* $|g(\text{cfs\_input}, \text{blur})| < 0.2$.

## Design

### Conditions (Phase 1, $n=30$)

| # | Condition        | Input transform           | Network transform            | Role                             |
|---|------------------|---------------------------|-------------------------------|----------------------------------|
| 1 | `pixel_baseline` | identity                  | identity                      | control                          |
| 2 | `blur_baseline`  | exp-2 Mild (blur/res/FOV) | identity                      | exp-2 replication anchor         |
| 3 | `cbs_baseline`   | identity                  | feature-map Gaussian smoothing | Sinha et al. 2020 replication    |
| 4 | `cfs_input`      | DCT band-pass schedule    | identity                      | isolated input-side CFS          |
| 5 | `cfs_net`        | identity                  | kernel-mask schedule           | isolated network-side CFS        |
| 6 | `cfs_coupled`    | DCT band-pass (phase-locked) | kernel-mask (phase-locked) | **headline condition**           |

All use the same DDQN + dueling network, extrinsic-only reward, 25k timesteps, deterministic pixel-only final evaluation.

### Schedule (Phase 1, pre-registered)

Sigmoidal interpolation with $k=12$, $\mu=0.5$:

- Input-side `freq_cutoff`: $f_{hi}$ grows from $0.25 \cdot f_{\text{Nyq}}$ at $p=0$ to $1.0 \cdot f_{\text{Nyq}}$ at $p=1$. $f_{lo}=0$ throughout (low-pass schedule).
- Network-side `kernel_mask_radius`: central-ring radius grows from $1.5$ px at $p=0$ (≈3×3 effective kernel) to $4.0$ px at $p=1$ (full $8\times8$).
- Coupled: both with identical $(k, \mu)$, coupling phase $\phi=0$.
- CBS: starts at smoothing $\sigma=1.0$ on feature maps, decays to 0 (linear).

### Phase 2 search space (BO-TPE)

4 continuous dimensions on `cfs_coupled`:

- $k \in [2, 20]$ (sigmoid steepness)
- $\mu \in [0.1, 0.9]$ (midpoint)
- $f_{hi,\text{end}} \in [0.5, 1.0]$ (fraction of Nyquist)
- $\phi \in [-0.2, +0.2]$ (coupling phase)

48 Optuna TPE trials × 3 seeds × 25k steps = 144 runs. `TPESampler(seed=0, n_startup_trials=8, multivariate=True)`.

### Phase 3 paired-offset reeval

Top-5 from Phase 2 × 2 offsets (`+10 000`, `+20 000`) × 3 base seeds (`42, 123, 456`) = 30 runs.

### Phase 4 mechanism analysis

- Per-condition Pearson $r(\text{pixel\_baseline}, \Delta)$ across matched seeds.
- 6×6 pairwise Hedges' g with Holm-Bonferroni.
- 4-design-space WC-gap catalogue (exp-1 GA/CMA/BO/RS × exp-3 BO × exp-4 grid × exp-6 BO).

## Phases

Dispatched to worker-0 only (user directive). Worker-0 may be sharing CPU with other sub-projects; default `--max-per-worker 2`, drop to 1 if load avg exceeds ~10.

### Phase 0 — scaffold & smoke (~1 day, ~2 GPU-h)

1. Repo created; `uv sync` OK on Mac and worker-0.
2. `tests/` pass.
3. Worker-0 smoke: 4 conditions × 2 seeds × 5k steps × cuda.
4. Gate: all complete, loss decreases, eval success > 0, no CUDA issues.

### Phase 1 — main comparison (~1.5 days, ~30 GPU-h)

- 6 conditions × 30 seeds × 25k steps = 180 runs.
- Per-run wall time ~10 min on 3090 at `max-per-worker 2`.
- 180 runs ÷ 2 concurrent ≈ 15 wall-hours on worker-0 alone.
- Monitor every 12h: WandB, completion count, `ssh ivantha-worker-0 'nvidia-smi && uptime'`.

### Phase 2 — BO-TPE HP search (~2 days, ~24 GPU-h)

- 48 trials × 3 seeds × 25k steps = 144 runs.
- `trials.jsonl` resumable.

### Phase 3 — winner's-curse reeval (~6 h, ~5 GPU-h)

- Top-5 × 2 offsets × 3 base seeds = 30 reeval runs.
- `gap = phase2_fitness - mean(reeval_fitness)`.

### Phase 4 — analysis + thesis integration (~0.5 day, local)

- Build tables + figures.
- Thesis draft gated on Phase 1-3 outcome (see outcomes A/B/C/D below).

## Scale-escalation / keep-training loop

- **A — headline positive (top venue):** `cfs_coupled` mean g ≥ 0.5, Holm-p < 0.01, post-reeval gap ≤ 5 pp, floor-lifting $r < -0.6$ on 4+ conditions. → freeze, write paper + thesis chapter.
- **B — moderate positive:** g ∈ [0.3, 0.5], Holm-p < 0.05. → Phase 2.5: re-run BO with refined bounds; extend Phase 1 to 50k/100k steps and $n = 50$.
- **C — null with strong floor-lifting:** g < 0.3 but $r < -0.5$ on ≥ 3 CFS conditions. → reframe headline around floor-lifting universality; submit to a DRL workshop.
- **D — null everywhere:** → document as negative result in thesis appendix, move to exp-7.

## Compute budget

| Phase | GPU-h | Wall-days (worker-0 only, max-per-worker 2) |
|-------|-------|---------------------------------------------|
| 0 | ~2 | 0.1 |
| 1 | ~30 | 1.5 |
| 2 | ~24 | 2 |
| 3 | ~5 | 0.25 |
| 4 | 0 (local) | 0.5 |
| **Total** | **~60** | **~4–5 days** |

## Risks

- **R1. CUDA/JAX interaction on worker-0.** Phase 0 smoke confirms.
- **R2. DCT overhead per step.** 63×63×3 DCT is ~0.1 ms; should be negligible but profile in Phase 0.
- **R3. Kernel-mask changes training dynamics drastically.** If `cfs_net` catastrophically fails (eval = 0 at p=0), fall back to a softer mask floor (e.g., $1 \cdot$ outer + $\alpha \cdot$ inner with $\alpha$ growing from 0.3).
- **R4. Worker-0 CPU contention.** Monitor `ssh ivantha-worker-0 uptime` during Phase 1; drop `--max-per-worker` to 1 if load exceeds ~10.

## Verification gates

- Phase 0: pytest green, 8 results.json produced, loss decreases, no NaN.
- Phase 1: 180 results.json; analyze_phase1.py renders 6-row summary + Hedges' g + Holm-p + floor-lifting r.
- Phase 2: trials.jsonl has 48 trials; top-5 pre-registered.
- Phase 3: 30 reeval results.json; rank-flip check; post-correction headline.
- Phase 4: 3-panel publication figure + thesis chapter draft.
