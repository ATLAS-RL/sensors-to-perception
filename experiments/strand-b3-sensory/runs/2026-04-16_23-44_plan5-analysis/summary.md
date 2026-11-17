# Plan 5 Thread 1 / Thread 3 — canonical variance analysis (final n=25)

**Generated**: 2026-04-18 23:44 IST
**Script**: `scripts/analyze_variance.py`
**Source pool**: `runs/2026-04-16_04-52_plan5-a1-progwd-100k/` (25 pixel_baseline + 25 progwd_abs10k seeds at 100k Craftax-Classic steps)
**Code SHA (pre-closeout)**: `623a839ab05a6f393e1356e0f24b76ca2d880575`
**Machine-readable**: [`variance_summary.json`](variance_summary.json)

## Headline (Plan 5 Thread 3, n=25 paired)

| metric | value |
|---|---|
| μ pixel_baseline | 73.36% |
| σ pixel_baseline | 12.42 |
| μ progwd_abs10k | 70.68% |
| σ progwd_abs10k | **7.79** |
| mean Δ (progwd − pixel) | −2.68 pp |
| **σ-ratio** | **0.627** |
| canonical bootstrap 95% CI (200k resamples) | **[0.4511, 0.8880]** |
| Pitman-Morgan p | **0.029** |
| Levene p | **0.011** |

Contemporaneous campaign gate (σ-ratio ≤ 0.7, PM p < 0.05): **PASS at
n=25**. This label is superseded for inference: the registration stopped at
n=10, where PM \(p=0.0905\), and the continuation to 25 pairs was unplanned.
The \(p=0.0294\) result is exploratory.

## Thread 1 context (25k pools, null)

| pool | n | σ-ratio | CI | PM p |
|---|---|---|---|---|
| Plan 3 `aux_w1.0` | 17 | 0.90 | [0.61, 1.18] | 0.664 |
| Plan 4 `progwd_abs10k` | 10 | 1.16 | [0.79, 2.34] | 0.674 |
| Plan 4 `pixcur_abs10k` | 5 | 0.73 | [0.10, 4.95] | 0.611 |

All three 25k pools return null variance signal. The effect only emerges at 100k — it is horizon-specific.

## Prior snapshots

Earlier `runs/*plan5-analysis*/variance_summary.json` snapshots (Apr 16–18)
record the campaign's evolution as seeds completed. This directory is the
campaign's final \(n=25\) snapshot, not the registered \(n=10\) stop. The
canonical thesis-facing recomputation is
`../2026-04-16_04-52_plan5-a1-progwd-100k/canonical_variance_result.json`.

## Related files

- [`../2026-04-16_04-52_plan5-a1-progwd-100k/run.md`](../2026-04-16_04-52_plan5-a1-progwd-100k/run.md) — full campaign record with per-seed Δ table, gate verdict, operational notes.
- [`../../PLAN5.md`](../../PLAN5.md) — plan document with Results section covering all three threads.
- [`../../scripts/analyze_variance.py`](../../scripts/analyze_variance.py) — the analysis script.
