# Strand B.1 analysis data

The per-seed data and statistics ledger behind the prescribed-foveation results in
Strand B.1, plus the script that recomputes them.

The [Trial 9 audit](../../experiments/strand-b1-prescribed/README.md#trial-9-cohorts) links the individual results to the recorded weights. Prescribed indices 0 to 5 used 0.001410 and helped select Trial 9. Indices 6 to 35 are the fresh 30 and 6 to 125 the fresh 120, all at 0.001. The equal-scale comparison uses only the latter against default-geometry learned gaze at 0.001. A row index in this export is not a training seed.

## Files

| File | What it is |
|---|---|
| `per_seed_success.csv` | Per-seed final success rates. Columns: `condition`, `seed_index`, `eval_success_rate`. Conditions cover the registered prescribed and fixed-frame-centre arms, the later prescribed pool, and the learned-gaze arm. |
| `stats_results.json` | Machine-readable evidence ledger. Carries the registered 36/36 H1 result with explicit evidence-state denominators, so each reported number can be traced to the pool it came from. |
| `perrung_stats.py` | Recomputes the statistics from the CSV and cross-checks every value against the JSON. |

## Running it

```bash
python3 perrung_stats.py
```

No arguments needed; it defaults to the CSV sitting beside it. Pass a different CSV as the first
argument to point it elsewhere. It expects `stats_results.json` next to whichever CSV it reads.

The script prints one line per checked quantity and exits non-zero if any value disagrees with the
ledger. A clean run reports 21 `OK` lines covering the registered n, arm means, the delta in
percentage points, Hedges' *g*, Mann--Whitney *U*, the raw and four-test Holm-corrected *p*, the
later n=126 and fresh-120 pools, and the sign test. The registered effect and test statistics are
computed from the CSV before being compared with the JSON; they are not duplicated constants.

## What it recomputes

- The **registered H1 comparison** at n=36 per arm: prescribed 0.5911 against fixed-frame-centre
  0.5306, a difference of +6.06 pp, with Hedges' *g* = 0.365 and a four-test Holm-corrected
  *p* = 0.399. The contrast fails both registered H1 thresholds.
- The later **n=126 prescribed sensitivity**, whose mean falls to 0.5586, shrinking the difference
  against the same fixed-centre arm to +2.80 pp.
- The **fresh-120 prescribed-versus-learned contrast**, where prescribed (0.5502) sits 1.67 pp
  *below* learned gaze (0.5668) — the comparison reverses direction at equal scale.
- The **sign test** over the n=126 pool: 75 of 126 seeds above the fixed-centre median (0.53).

Read those together rather than separately. The registered gate is the one that governs the H1
verdict; the later pools are sensitivities reported alongside it, not replacements for it.

## Provenance

The two data files in this directory originate from the `papers` repository at commit `f33ee1b`, which is not published.
`perrung_stats.py` is a copy of the thesis-root script of the same name, with one change: its
default input path pointed into the private `papers` repository, so it only ran on a machine that
happened to have that repository checked out alongside the thesis. This copy defaults to the CSV
shipped beside it instead. Nothing else in the script differs.

See [`../../PROVENANCE.md`](../../PROVENANCE.md) for the full provenance record.
