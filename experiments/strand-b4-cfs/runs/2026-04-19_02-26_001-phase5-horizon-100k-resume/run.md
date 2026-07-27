# phase5: horizon-100k-resume

| Field | Value |
|---|---|
| Date | 2026-04-19 |
| Project | exp-6-cortical-frequency-scaffolding |
| Status | submitted |
| Worker | ivantha-worker-0 |
| Device | cuda |
| Conditions | ['cfs_net', 'cfs_input', 'cfs_coupled'] |
| Seeds (n) | [42, 123, 456, 789, 1337, 2026, 7, 99, 314, 1618] (10) |
| Timesteps | 100000 |
| Total runs | 30 |

## Why
TODO.

## What Changed
See `diff.patch`.

## Command
```bash
odysseus dispatch \
    --project exp-6-cortical-frequency-scaffolding \
    --workers ivantha-worker-0 --max-per-worker 2 \
    --commands-file runs/2026-04-19_02-26_001-phase5-horizon-100k-resume/tasks.txt
```

Raw per-seed results: `runs/2026-04-19_02-26_001-phase5-horizon-100k-resume/seeds/<condition>_seed_<NNNN>/results.json`

## Results
TODO.

**Gate:** TODO — GO / STOP / PIVOT.

## Next
TODO.
