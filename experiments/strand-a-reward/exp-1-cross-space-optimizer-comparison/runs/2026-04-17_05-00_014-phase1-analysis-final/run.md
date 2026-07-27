# Phase 1 final analysis — 4-point ladder + gap robustness + horizon-dependent ranking

| Field   | Value |
|---------|-------|
| Date    | 2026-04-17 |
| Project | exp-1-cross-space-optimizer-comparison |
| Status  | completed |

## Why

Consolidates all Phase 1 data (sanity b=24, mid b=48, full b=96, horizon-2x b=192) into a single analysis run with:
1. 4-point scale ladder figure and table (was 3-point in `009-phase1-analysis-n10`)
2. Pair-averaged winner's-curse gap robustness (h=100, passes A+B)
3. h=100 vs h=200 gap comparison (new — reveals horizon-dependent gap dynamics)
4. Post-correction rankings at both horizons

## Command

```bash
uv run python scripts/analyze_phase1.py \
  --sanity tmp/phase1-sanity \
  --mid tmp/phase1-mid \
  --full tmp/phase1-full \
  --horizon2x tmp/phase1-horizon2x \
  --out tmp/phase1-analysis-final
```

## Data inputs

| Scale | Dir | n seeds | methods |
|-------|-----|--------:|--------:|
| sanity (b=24) | `tmp/phase1-sanity` | 3 | 7 |
| mid (b=48) | `tmp/phase1-mid` | 3 | 7 |
| full (b=96) | `tmp/phase1-full` | 10 | 7 |
| horizon-2x (b=192) | `tmp/phase1-horizon2x` | 5 | 7 |

Reeval data: `tmp/phase1-full/*/seed_*/reevaluation{,_b}.json` (70+70) + `tmp/phase1-horizon2x/*/seed_*/reevaluation{,_b}.json` (35+35).

## Outputs

All in `tmp/phase1-analysis-final/`:

| File | Description |
|------|-------------|
| `scale_ladder.png` | 4-point mean fitness vs budget, one line per method |
| `results_table.md` | Markdown + LaTeX table |
| `pairwise_full.json` | All 21 pairwise Hedges' g + Holm p at h=100 |
| `pairwise_horizon2x.json` | All 21 pairwise at h=200 |
| `gap_robustness.json` | Per-method pair-averaged gap (h=100) |
| `gap_robustness.md` | Gap table + pairwise Holm table |
| `summary.json` | Per-(scale, method) mean/std/CI |
| `analysis.md` | Narrative summary |
| `anytime_full.png` | Best-so-far vs eval idx at full scale |

## Paper-grade findings

### 1. Scale ladder (raw optimization-phase fitness)

| Method | b=24 (n=3) | b=48 (n=3) | b=96 (n=10) | b=192 (n=5) |
|--------|----------:|----------:|----------:|-----------:|
| GA | 0.828 | 0.813 | 0.817 | 0.826 |
| RS | 0.814 | 0.810 | 0.813 | 0.815 |
| BO | 0.817 | 0.823 | 0.824 | 0.830 |
| CMA-ES | 0.809 | 0.819 | 0.825 | 0.828 |
| Extrinsic | 0.806 | 0.783 | 0.814 | 0.786 |
| Hand-tuned | 0.608 | 0.671 | 0.600 | 0.734 |
| Uniform | 0.460 | 0.578 | 0.559 | 0.592 |

**Key mechanism-curve features:**
- BO and CMA-ES rise monotonically — budget-efficient methods that improve with more evaluations
- GA peaks at b=24, dips at b=48, partially recovers — classic exploitation pattern
- Extrinsic rises to b=96 then drops at b=192 — pure extrinsic reward doesn't scale with longer training
- Hand-tuned surges +0.134 at b=192 — a sensible intrinsic+extrinsic mix benefits enormously from horizon

### 2. Winner's-curse gap (h=100, pair-averaged)

Selection-pressure ordering confirmed: GA (+0.096) ≫ BO (+0.057) > RS (+0.052) > CMA-ES (+0.040) ≫ Extrinsic (+0.002). Holm-significant pairs: BO > Extrinsic (p=0.0004), CMA-ES > Extrinsic (p=0.033).

### 3. Horizon-dependent gap dynamics (h=100 vs h=200)

| Method | h=100 gap | h=200 gap | Direction |
|--------|----------:|----------:|-----------|
| GA | +0.096 | +0.071 | Shrinks (−0.025) |
| BO | +0.057 | +0.082 | Grows (+0.025) |
| RS | +0.052 | +0.083 | Grows (+0.032) |
| CMA-ES | +0.040 | +0.067 | Grows (+0.026) |
| Extrinsic | +0.002 | +0.001 | Flat |

GA is the only search method whose winner's-curse gap reduces with longer horizon. All others grow — more training time creates more room for noise-driven overfit at selection. This may explain why GA is the only method that improves in post-correction rank between h=100 (#5) and h=200 (#3).

### 4. Post-correction rankings

| Rank | h=100 (post-correction) | h=200 (post-correction) |
|-----:|-------------------------|-------------------------|
| 1 | Extrinsic (0.807) | Extrinsic (0.785) |
| 2 | CMA-ES (0.784) | CMA-ES (0.763) |
| 3 | RS (0.781) | GA (0.755) |
| 4 | BO (0.769) | BO (0.749) |
| 5 | GA (0.710) | RS (0.732) |
| 6 | Hand-tuned (0.654) | Hand-tuned (0.669) |
| 7 | Uniform (0.586) | Uniform (0.648) |

**Extrinsic Only wins post-correction at both horizons.** The null hypothesis — "no intrinsic motivation is needed for this reward-weight space" — holds across the full budget/horizon spectrum. GA improves #5→#3 at h=200 but remains below the Extrinsic baseline.

## Supersedes

`runs/2026-04-15_05-50_009-phase1-analysis-n10/` (3-point ladder, single-offset gap).

---

## Addendum 2026-07-12: corrected-track inference added; headline values superseded (audit F11, F12)

**Provenance.** No training or reeval re-run; all per-seed results.json and
reevaluation{,_b}.json sidecars stand. The 2026-07-12 commit extends
`scripts/analyze_phase1.py` with a corrected track (per-seed pair-averaged reeval =
mean of the +10k/+20k passes; bootstrap CIs; Welch + Holm over all 21 pairs) and
restricts method discovery to the 7 Craftax dirs.

**F11.** This run's corrected ranking (Extrinsic 0.8071 > CMA-ES 0.7835 > RS 0.7812 >
BO 0.7694 > GA 0.7099) was hand-derived from a single reeval pass and carried no
inference; it was also inconsistent with the pair-averaged gap table (raw minus gap
does not reproduce it). Canonical replacement, balanced n=10 shared-seed pool
[42,123,456,789,1234,1337,2345,3456,4567,5678], pair-averaged:

| rank | method | corrected | 95% CI | gap |
|---|---|---|---|---|
| 1 | Extrinsic Only | 0.812 | [0.808, 0.816] | +0.002 |
| 2 | CMA-ES | 0.785 | [0.770, 0.801] | +0.040 |
| 3 | BO (TPE) | 0.768 | [0.755, 0.781] | +0.057 |
| 4 | Random Search | 0.761 | [0.734, 0.787] | +0.052 |
| 5 | GA | 0.721 | [0.674, 0.763] | +0.096 |
| 6 | Hand-tuned | 0.621 | [0.596, 0.650] | −0.021 |
| 7 | Uniform | 0.586 | [0.540, 0.625] | −0.027 |

Holm: Extrinsic beats GA (0.049), BO (0.0015), RS (0.049); vs CMA-ES g=1.34 but Holm
0.085 (not separable at n=10; separable on the extended n=15 pools). Searchers are
mutually indistinguishable (min Holm 0.22).

**F12.** The old RS > BO mid-cluster ordering does not survive pair-averaging (BO 0.768
> RS 0.761 on the same n=10 pool); the ordering is not significant in either direction
(Holm 0.69) and should not be leaned on.

Thesis tab:strand-a-corrected + prose updated the same day. Extended-pool (n=15 for
ga/bayesian_opt/cma_es) outputs live alongside the corrected-track artifacts; the
balanced n=10 values are canonical for cross-method claims.
