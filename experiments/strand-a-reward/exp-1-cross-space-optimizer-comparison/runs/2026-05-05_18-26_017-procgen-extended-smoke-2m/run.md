# Phase 3 Procgen — 2M-timestep smoke (2 cells, worker-1)

| Field   | Value |
|---------|-------|
| Date    | 2026-05-05 |
| Project | exp-1-cross-space-optimizer-comparison |
| Status  | done (2/2) |

## Why

Phase 1 of the [`drop-or-fix-the-velvet-coral`](~/.claude/plans/drop-or-fix-the-velvet-coral.md) plan. Validates the new `--training-timesteps` plumbing end-to-end on worker-1 before committing 25× wall to the full campaign at 2M timesteps. Two cells chosen as most-diagnostic: extrinsic-only (cleanest "can the agent learn at all?" signal, no schedule-induced negative transfer) and ga (the Phase 2 strongest-on-Craftax sensory-schedule chromosome).

Decision criterion (per plan):
- Either cell `crossenv_success_rate > 0.10` → escape signal, proceed to Phase 2.
- Both cells at floor (`success_rate ≤ 0.05` and `fitness ≤ 0.32`) → strengthened-floor finding, also proceed.
- Crash → halt and triage.

## Outcome

| Cell | sr | fit | Verdict |
|------|----|-----|---------|
| extrinsic_only seed 1 | 0.1875 | 0.5320 | escape ✓ |
| ga seed 1             | 0.1375 | 0.5102 | escape ✓ |

Both cells cleared the 0.10 success-rate threshold and fitness well above the 0.32 floor band. **Proceeded to Phase 2** (`runs/2026-05-05_20-15_018-procgen-extended-2m-horizon/`).

## Command

```bash
bash scripts/enqueue_phase3_procgen_extended.sh smoke
```

(See the Phase 2 [`run.md`](../2026-05-05_20-15_018-procgen-extended-2m-horizon/run.md) for the full per-cell command template.)
