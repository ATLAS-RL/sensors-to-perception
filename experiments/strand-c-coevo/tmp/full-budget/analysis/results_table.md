## Phase 1 leaderboard (pre-reeval)

| Rank | Method | Mean | Std | 95% CI | n |
|-----:|--------|-----:|----:|--------|--:|
| 1 | Bayesian Opt (TPE) | 0.8274 | 0.0000 | [0.8274, 0.8274] | 1 |
| 2 | GA | 0.8199 | 0.0000 | [0.8199, 0.8199] | 1 |
| 3 | Extrinsic Only | 0.8036 | 0.0183 | [0.7829, 0.8178] | 3 |

## Pairwise comparisons (Welch + Holm-Bonferroni across 21 pairs)

| A | B | Mean diff (A−B) | Hedges' g | raw p | Holm p |
|---|---|---------------:|----------:|------:|-------:|
| GA | Bayesian Opt (TPE) | -0.0075 | +nan | nan | 1 |
| GA | Extrinsic Only | +0.0162 | +nan | nan | 1 |
| Bayesian Opt (TPE) | Extrinsic Only | +0.0238 | +nan | nan | 1 |

## LaTeX

```latex
\begin{tabular}{lrrrr}
\toprule
Method & Mean & Std & 95\% CI & $n$ \\
\midrule
Bayesian Opt (TPE) & 0.8274 & 0.0000 & [0.8274, 0.8274] & 1 \\
GA & 0.8199 & 0.0000 & [0.8199, 0.8199] & 1 \\
Extrinsic Only & 0.8036 & 0.0183 & [0.7829, 0.8178] & 3 \\
\bottomrule
\end{tabular}
```
