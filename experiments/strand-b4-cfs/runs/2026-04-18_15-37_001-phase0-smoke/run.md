# phase0: smoke

| Field | Value |
|---|---|
| Date | 2026-04-18 |
| Project | exp-6-cortical-frequency-scaffolding |
| Status | completed |
| Worker | ivantha-worker-0 |
| Device | cuda |
| Conditions | pixel_baseline, cfs_input, cfs_net, cfs_coupled |
| Seeds (n) | 42, 123 (2) |
| Timesteps | 5000 |
| Total runs | 8 |
| Wall time | ~4 min |

## Why
Validate the DDQN + DCT band-pass + kernel-mask code paths end-to-end on
worker-0 CUDA before committing to the 180-run Phase 1 campaign. Gate
criteria: all 4 conditions complete, no CUDA/JAX crash, eval success > 0.

## What Changed
Sub-project bootstrap — no baseline to diff against. See PLAN.md for the
research design.

## Command
```bash
~/.local/share/uv/tools/odysseus/bin/python3 -m odysseus.dispatch \
    --project exp-6-cortical-frequency-scaffolding \
    --workers ivantha-worker-0 --max-per-worker 2 \
    --commands-file runs/2026-04-18_15-37_001-phase0-smoke/tasks.txt
```

(The odysseus CLI's top-level argparse consumes `--project` incorrectly
when the dispatch subcommand has only REMAINDER args; calling the
`odysseus.dispatch` module directly bypasses the quirk and is what the
exp-6 scripts use.)

Raw per-seed results: `seeds/<condition>_seed_<NNNN>/results.json`.

## Results
| Condition | n | mean success | mean fitness |
|---|---:|---:|---:|
| pixel_baseline | 2 | 0.9667 | 0.6195 |
| cfs_input | 2 | 0.9500 | 0.5984 |
| cfs_net | 2 | 0.9167 | 0.5973 |
| cfs_coupled | 2 | 0.7833 | 0.5249 |

All conditions produce non-zero eval success, loss curves consistent with
standard DDQN training, no CUDA deadlock. CFS conditions pay the expected
early-training cost (agents still inside the sigmoidal curriculum at 5k/5k
steps): `cfs_coupled` is the deepest hit (−18 pp success, −0.095 fitness
vs pixel_baseline) since it stacks DCT input + kernel-mask simultaneously.

**Gate:** GO. All code paths exercised; worker-0 CUDA + Craftax pipeline
validated; no infrastructure issues. Phase 1 dispatched immediately.

## Next
Phase 1: 6 conditions × 30 seeds × 25000 steps = 180 runs.
Tasks already generated at `runs/2026-04-18_15-40_001-phase1-main/tasks.txt`.
Analysis after all seeds complete will confirm whether the CFS conditions
recover (and ideally surpass) `pixel_baseline` at full training horizon
where the curriculum has concluded.
