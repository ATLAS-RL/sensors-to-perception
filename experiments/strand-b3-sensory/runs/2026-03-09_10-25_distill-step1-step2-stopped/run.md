# Distillation Step 1 & Step 2: Stopped Due to Worker Path Bug

| Field   | Value |
|---------|-------|
| Date    | 2026-03-09 |
| Project | exp-2-progressive-sensory-development |
| Status  | failed |

## Why

Continue the distillation experiment pipeline. Step 1 had already completed pixel_baseline (3/3 seeds) in a prior submission; this run aimed to complete the symbolic_baseline condition. Step 2 was submitted fresh to train symbolic teachers and then run all 3 conditions (pixel_baseline, symbolic_baseline, distill_q_values).

## What Changed

Since the last commit (`546dac6`):
- Added `--target-worker` CLI arg to step2/step3/step4 scripts for worker pinning
- Changed `output_dir` from relative `"tmp"` to absolute Mac path in step2/step3/step4
- Fixed `train_teacher` to use actual `obs_shape` instead of dummy `(64, 64, 3)` for composite reward creation

See `diff.patch` for exact changes.

## Command

**Step 1 (continued):**
```
RAY_ADDRESS=192.168.1.240:6380 ray job submit --no-wait \
  --working-dir . \
  -- .venv/bin/python scripts/run_distill_step1.py \
     --ray --gpus-per-task 0.25 --target-worker 192.168.1.194
```

- **Job ID**: `raysubmit_a31KuGyRGpiTLTMB`

**Step 2 (new):**
```
RAY_ADDRESS=192.168.1.240:6380 ray job submit --no-wait \
  --working-dir . \
  -- .venv/bin/python scripts/run_distill_step2.py \
     --ray --gpus-per-task 0.25 --target-worker 192.168.1.194
```

- **Job ID**: `raysubmit_W4vq7aRrJcrQDhJH`

**Raw results**: `tmp/distill_step1/` and `tmp/distill_step2/`

## Configuration

| Parameter | Value |
|-----------|-------|
| Conditions (Step 1) | 2 (pixel_baseline, symbolic_baseline) |
| Conditions (Step 2) | 3 (pixel_baseline, symbolic_baseline, distill_q_values) |
| Seeds | 3 [42, 123, 456] |
| Timesteps | 25,000 |
| GPUs per task | 0.25 |
| Checkpoint interval | 5,000 |
| Final eval episodes | 100 |
| Target worker | 192.168.1.194 (worker-1, RTX 3090) |
| Distill config | temperature=3.0, distill_weight=1.0, aux_weight=0.5, withdrawal=linear |

## Results

### Step 1: Partial (pixel_baseline complete from prior run)

| Condition | Seeds Done | Success Rate | Avg Reward | Notes |
|-----------|-----------|-------------|------------|-------|
| pixel_baseline | 3/3 | 0.607 ± 0.162 | 61.0 ± 42.5 | Completed in prior submission |
| symbolic_baseline | 0/3 | -- | -- | Stopped before completion |

Per-seed pixel_baseline (step 1):
| Seed | Success Rate | Avg Reward | Steps |
|------|-------------|------------|-------|
| 42   | 0.690       | 91.8       | 25,120 |
| 123  | 0.380       | 0.9        | 25,202 |
| 456  | 0.750       | 90.3       | 25,071 |

### Step 2: Partial (pixel_baseline complete from prior run)

| Condition | Seeds Done | Success Rate | Avg Reward | Notes |
|-----------|-----------|-------------|------------|-------|
| pixel_baseline | 3/3 | 0.640 ± 0.172 | 62.4 ± 41.1 | Completed in prior submission |
| symbolic_baseline | 0/3 | -- | -- | Not started (teachers needed first) |
| distill_q_values | 0/3 | -- | -- | Not started (teachers needed first) |

Per-seed pixel_baseline (step 2):
| Seed | Success Rate | Avg Reward | Steps |
|------|-------------|------------|-------|
| 42   | 0.850       | 109.1      | 25,094 |
| 123  | 0.430       | 8.9        | 25,075 |
| 456  | 0.640       | 69.2       | 25,090 |

## Failure Analysis

Both jobs were manually stopped after discovering a **fatal bug in the Ray runner's file I/O path handling**.

### Bug: Teacher checkpoint save uses Mac path on Linux worker

- `ray_runner.py` line 205 passes `save_path` as an absolute Mac path (`/Users/ivantha/...`) to the remote `_ray_train_teacher_impl` function
- Inside the remote function, `train_teacher` calls `agent.save(save_path)` on the **worker node** (Linux)
- The Mac path `/Users/ivantha/...` does not exist on worker-1 (192.168.1.194)
- No SMB/NFS mount maps this path on the worker

**Impact:**
- Step 1 (`_ray_distillation_train_impl`) is unaffected because it returns results to the driver (Mac) via `ray.get()`, and the driver writes files locally. No file I/O on worker.
- Step 2 (`_ray_train_teacher_impl`) **will crash** when teacher training finishes and attempts `agent.save(save_path)` on the worker. The training completes but the checkpoint cannot be saved.

**Fix needed:** Either:
1. Save teacher to a temp path on worker and return the state dict via `ray.get()`, saving on the driver side, or
2. Mount the shared filesystem on workers, or
3. Use a worker-local path and transfer the file after completion

### GPU verification

At time of stopping, `nvidia-smi` on worker-1 confirmed all 4 training processes were active:
- 3x `_ray_distillation_train_impl` (step 1 symbolic_baseline, 722 MiB each)
- 1x `_ray_train_teacher_impl` (step 2 teacher, 722 MiB)
- GPU util: 19%, total GPU memory: 3,361 MiB / 24,576 MiB

Training was proceeding correctly; only the eventual file save would have failed.

## Next

Fix the teacher checkpoint save path bug in `ray_runner.py` before resubmitting. The simplest fix is to save to a temp file on the worker and return the state dict bytes via Ray, then write on the driver.
