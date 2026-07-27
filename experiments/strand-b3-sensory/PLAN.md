# Experiment Plan: Progressive Sensory Development for RL Agents

## Research Questions

1. **Does progressive sensory development improve RL training?** Compare curriculum-based sensory schedules against full perception and fixed degradation baselines.
2. **When should degradation clear?** Preliminary results showed that schedule timing relative to training length is the critical factor — 10k results reversed at 50k.
3. **Which sensory dimensions matter most?** Ablation study isolating blur, resolution, FOV, and color channels.
4. **Does dimension ordering matter?** Test whether bio-inspired ordering (FOV → Resolution → Blur → Color) outperforms alternatives.
5. **How does degradation intensity affect learning?** Find the optimal initial degradation level.

## Shared Experimental Settings

| Parameter | Value |
|---|---|
| Agent | Double DQN, dueling architecture |
| Observation | 63×63 RGB, float32 |
| Actions | 17 discrete (Craftax) |
| Episode length | 500 max steps |
| Reward weights | curiosity=1.0, exploration=0.5, skill=2.0, death=5.0, entropy=0.05 |
| Seeds | 10 per condition: [42, 123, 456, 789, 1337, 2024, 3141, 4242, 5678, 9999] |
| Default training | 100k timesteps |
| Checkpoint eval | 30 episodes every 10k steps |
| Final eval | 100 episodes, full fidelity, deterministic policy |
| Environment | Craftax-Classic |

## Statistical Methodology

- **Omnibus test**: Kruskal-Wallis (non-parametric, appropriate for n=10)
- **Pairwise tests**: Wilcoxon rank-sum with Bonferroni correction
- **Effect sizes**: Cohen's d with Hedges' correction, Cliff's delta
- **Confidence intervals**: BCa bootstrap (10,000 resamples)
- **Variance equality**: Brown-Forsythe test
- **Reporting**: Exact p-values, effect sizes with CIs, all per-seed results

## Experiments

### Experiment 1: Main Comparison (80 runs)

The central result. 8 conditions × 10 seeds.

| # | Condition | Description |
|---|---|---|
| 1 | Full Perception | No degradation (baseline) |
| 2 | Fixed Mild | Constant ~50% fidelity |
| 3 | Fixed Heavy | Constant ~25% fidelity |
| 4 | Linear Development | All 4 dims linear, clear by 50% |
| 5 | Inverse Development | Anti-curriculum control |
| 6 | Early Clearing | Bio-order, clear by 20% |
| 7 | Mid Clearing | Bio-order, clear by 50% |
| 8 | Late Clearing | Bio-order, clear by 80% |

**Key comparisons**: Early-Clearing vs Full Perception, Early vs Late Clearing, Inverse vs Full.

### Experiment 2: Dimension Ablation (40 runs)

Which dimension contributes most? 4 conditions × 10 seeds.

| # | Condition | Develops | Others |
|---|---|---|---|
| 1 | Blur Only | Blur σ 2.0→0.0 | Full |
| 2 | Resolution Only | Res 48→63 | Full |
| 3 | FOV Only | FOV 0.7→1.0 | Full |
| 4 | Color Only | Color 0.5→1.0 | Full |

### Experiment 3: Dimension Ordering (50 runs)

5 conditions × 10 seeds.

| # | Condition | Midpoint order |
|---|---|---|
| 1 | Bio-Inspired | FOV→Res→Blur→Color |
| 2 | Anti-Bio | Color→Blur→Res→FOV |
| 3 | Simultaneous | All same midpoint |
| 4 | Blur First | Blur→FOV→Color→Res |
| 5 | Random | Random permutation |

### Experiment 4: Timing Study (60 runs)

The critical experiment. 6 conditions × 10 seeds.

| # | Clear-by fraction |
|---|---|
| 1 | 10% (ultra-early) |
| 2 | 20% (early) |
| 3 | 35% (moderate) |
| 4 | 50% (mid) |
| 5 | 75% (late) |
| 6 | 100% (full training) |

### Experiment 5: Schedule Shape (50 runs)

5 conditions × 10 seeds. Tests sigmoid steepness as shape proxy.

### Experiment 6: Training Length Scaling (150 runs)

3 conditions × 5 budgets × 10 seeds. Budgets: 25k, 50k, 100k, 200k, 500k.

### Experiment 7: Degradation Intensity (50 runs)

5 levels: ~85%, ~65%, ~50%, ~30%, ~15% initial fidelity.

## Execution Order

1. **Exp 1** first (baseline shared with Exp 2)
2. **Exp 2-5** can run in parallel
3. **Exp 6** last (longest, builds on findings from 1-5)
4. **Exp 7** can run anytime

## Compute Budget

| Experiment | Runs | Est. GPU-Hours |
|---|---|---|
| Exp 1 | 80 | ~7 |
| Exp 2 | 40 | ~3 |
| Exp 3 | 50 | ~4 |
| Exp 4 | 60 | ~5 |
| Exp 5 | 50 | ~4 |
| Exp 6 | 150 | ~40 |
| Exp 7 | 50 | ~4 |
| **Total** | **~500** | **~67** |

~3 days single GPU, ~1 day with 4 workers.

## Expected Outputs

### Figures
- Bar charts with CI error bars (all experiments)
- Learning curves with shaded CI (Exp 1, 6)
- Timing heatmap (Exp 4)
- Scaling curves — condition × budget interaction (Exp 6)
- Swarm/strip plots showing per-seed results (all)

### Tables
- Main comparison (Exp 1)
- Ablation ranking (Exp 2)
- Pairwise statistical comparisons (Exp 1, 3, 4)
- Scaling interaction (Exp 6)

---

## Scaling Reversal Discovery

Phase 2 (50k timesteps) showed Clear by 5% beating Full Perception by +20pp. Phase 3 (100k timesteps) reversed this — Full Perception won at 78.2% while Clear by 5% dropped to 67.5%. This is the same 010→011 reversal pattern: curriculum benefits are transient and disappear with longer training.

**Root cause:** The clearing fraction is **relative to total training length**, but learning dynamics (epsilon decay, replay buffer turnover, network convergence) operate on **absolute step counts**. At 50k, "clear by 5%" = 2,500 degraded steps (short enough to recover). At 100k, it means 5,000 steps — half the exploration phase — taking gradient updates on heavily degraded observations. Full Perception never has this handicap.

**Contributing factor:** All Phase 2–3 runs used `buffer_size=5000` (reduced from default 20,000 for OOM), which may have inflated the curriculum's relative advantage at shorter horizons.

See `runs/2026-03-02_00-00_phase3-confirmation/run.md` for detailed results.
