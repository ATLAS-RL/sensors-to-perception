# phase1: main

| Field | Value |
|---|---|
| Date | 2026-04-18 |
| Project | exp-6-cortical-frequency-scaffolding |
| Status | submitted |
| Worker | ivantha-worker-0 |
| Device | cuda |
| Conditions | ['pixel_baseline', 'blur_baseline', 'cbs_baseline', 'cfs_input', 'cfs_net', 'cfs_coupled'] |
| Seeds (n) | [42, 123, 456, 789, 1337, 2026, 7, 99, 314, 1618, 1997061688, 805191185, 944753526, 490456439, 430409188, 1769450061, 577054978, 824001043, 1095310416, 1218551369, 545313614, 1401941103, 2066460028, 1784468997, 1603982938, 98099339, 138683752, 517590401, 840957478, 1316158055] (30) |
| Timesteps | 25000 |
| Total runs | 180 |

## Why
TODO.

## What Changed
See `diff.patch`.

## Command
```bash
odysseus dispatch \
    --project exp-6-cortical-frequency-scaffolding \
    --workers ivantha-worker-0 --max-per-worker 2 \
    --commands-file runs/2026-04-18_15-40_001-phase1-main/tasks.txt
```

Raw per-seed results: `runs/2026-04-18_15-40_001-phase1-main/seeds/<condition>_seed_<NNNN>/results.json`

## Results
TODO.

**Gate:** TODO — GO / STOP / PIVOT.

## Next
TODO.
