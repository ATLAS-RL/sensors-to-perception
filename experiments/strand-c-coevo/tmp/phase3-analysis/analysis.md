# Phase 3 Mechanism Analysis

Phase 1 dir: `tmp/phase1`
Phase 3 dir: `tmp/phase3-factorial`

## H3 — Reward × sensory interaction

- η²_reward     = 0.0184
- η²_sensory    = 0.0002
- η²_interaction = 0.0020
- permutation p(interaction > 0) = 0.6267
- threshold 30%·max(main) = 0.0055
- **H3 verdict: NOT SUPPORTED**

## H4 — Conditional positivity

- Hedges' g (reward effect | full sensors):         -0.360
- Hedges' g (reward effect | impoverished sensors): -0.408
- Δ = -0.048
- **H4 verdict: SUPPORTED**

## Phase 3 factorial variant effects (Hedges' g vs self-control)

| config | axis | variant | n | mean | g vs self |
|-------:|------|---------|--:|------|----------:|
| top1 | reward | extrinsic_only | 5 | 0.8144 | +0.468 |
| top1 | reward | hand_tuned | 5 | 0.6147 | -1.859 |
| top1 | reward | self | 5 | 0.8122 | — |
| top1 | reward | uniform | 5 | 0.7449 | -0.950 |
| top1 | sensor | fixed_heavy | 5 | 0.8104 | -0.621 |
| top1 | sensor | fixed_mild | 5 | 0.8013 | -1.058 |
| top1 | sensor | full_perception | 5 | 0.7108 | -0.581 |
| top1 | sensor | self | 5 | 0.8152 | — |
| top2 | reward | extrinsic_only | 5 | 0.8054 | -0.481 |
| top2 | reward | hand_tuned | 5 | 0.6416 | -2.741 |
| top2 | reward | self | 5 | 0.8166 | — |
| top2 | reward | uniform | 5 | 0.6006 | -2.678 |
| top2 | sensor | fixed_heavy | 5 | 0.7753 | -0.542 |
| top2 | sensor | fixed_mild | 5 | 0.8006 | -0.848 |
| top2 | sensor | full_perception | 5 | 0.8169 | +1.786 |
| top2 | sensor | self | 5 | 0.8103 | — |
| top3 | reward | extrinsic_only | 5 | 0.7745 | -0.156 |
| top3 | reward | hand_tuned | 5 | 0.5977 | -2.254 |
| top3 | reward | self | 5 | 0.7830 | — |
| top3 | reward | uniform | 5 | 0.5652 | -2.991 |
| top3 | sensor | fixed_heavy | 5 | 0.7619 | -0.152 |
| top3 | sensor | fixed_mild | 5 | 0.8071 | +0.488 |
| top3 | sensor | full_perception | 5 | 0.8013 | +0.392 |
| top3 | sensor | self | 5 | 0.7785 | — |
| top4 | reward | extrinsic_only | 5 | 0.7414 | +0.165 |
| top4 | reward | hand_tuned | 5 | 0.6678 | -0.658 |
| top4 | reward | self | 5 | 0.7272 | — |
| top4 | reward | uniform | 5 | 0.6743 | -0.499 |
| top4 | sensor | fixed_heavy | 5 | 0.7846 | +0.238 |
| top4 | sensor | fixed_mild | 5 | 0.7206 | -0.570 |
| top4 | sensor | full_perception | 5 | 0.7855 | +0.263 |
| top4 | sensor | self | 5 | 0.7658 | — |
| top5 | reward | extrinsic_only | 5 | 0.8108 | +0.857 |
| top5 | reward | hand_tuned | 5 | 0.5919 | -1.136 |
| top5 | reward | self | 5 | 0.7893 | — |
| top5 | reward | uniform | 5 | 0.5821 | -2.375 |
| top5 | sensor | fixed_heavy | 5 | 0.8138 | +0.790 |
| top5 | sensor | fixed_mild | 5 | 0.8045 | +0.559 |
| top5 | sensor | full_perception | 5 | 0.8023 | +0.502 |
| top5 | sensor | self | 5 | 0.7815 | — |