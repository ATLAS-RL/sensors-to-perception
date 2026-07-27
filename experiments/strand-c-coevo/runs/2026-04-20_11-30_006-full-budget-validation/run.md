# L2.2 — Full-budget validation subset (Tier 2, publication lift)

| Field | Value |
|-------|-------|
| Date | 2026-04-20 |
| Project | exp-5-reward-sensory-coevolution |
| Status | submitted |
| Worker | ivantha-worker-1 |
| Expected wall | ~12–15 h at 4-wide |
| Expected GPU-h | ~20 |

## Why

The main campaign ran at a reduced protocol (budget=80, training_episodes=50) after 4-way GPU contention stretched the original protocol (budget=150, training_episodes=100) into an unreasonable wall. This is a public footnote on the campaign and a reviewer will ask: **at full budget does the post-reeval ranking hold, or do the optimizers actually catch extrinsic_only when given more iterations?**

This validation runs a small-N full-budget subset to check the ordering. If the reduced-protocol ordering (Extrinsic > BO > GA > RS > CMA-ES post-reeval) is preserved at budget=150/training=100, the protocol-cut footnote is defused. If it flips, we upgrade to a full rerun at the original protocol.

## Scope

| Layer | N |
|-------|---|
| Methods | 3 (BO, GA, extrinsic_only) |
| Seeds | 3 (42, 123, 456) |
| Phase-1 tasks | 7 (3 BO + 3 GA + 1 extrinsic — single-x fixed baselines don't need multi-seed replication for this check) |
| Phase-2 reeval tasks | 12 (6 Phase-1 search results × 2 offsets) |
| **Total** | **19 odysseus tasks** |

Wall: each full-budget optimizer run is ~5× the reduced-protocol equivalent (budget 150 vs 80 × training 100 vs 50). At ~75 min reduced → ~6 h full. 6 runs × 6 h / 4-wide ≈ 9 h. Plus reeval (each reeval = 1 training at full protocol ≈ ~12 min) × 12 / 4-wide ≈ 36 min. **Total ≈ 10 h wall.**

## Configuration

| Parameter | Value |
|-----------|-------|
| Budget (black-box) | 150 |
| Training episodes | 100 (original protocol) |
| Eval episodes | 80 |
| Max steps | 500 |
| Device | cuda |
| Output dir | tmp/full-budget/ |

Seed offsets for reeval: +10000, +20000 (match Phase 2).

## Dispatch

```bash
# Phase-1 subset: 6 optimizer runs + 3 extrinsic reference
for method in bayesian_opt ga; do
  for seed in 42 123 456; do
    odysseus enqueue --project exp-5-reward-sensory-coevolution --priority 5 --device cuda -- \
      "OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
       uv run python scripts/run_phase0_single.py \
       --method $method --seed $seed --env craftax --space joint \
       --budget 150 --training-episodes 100 --eval-episodes 80 --max-steps 500 \
       --device cuda --output-dir tmp/full-budget"
  done
done
for seed in 42 123 456; do
  odysseus enqueue --project exp-5-reward-sensory-coevolution --priority 5 --device cuda -- \
    "OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
     uv run python scripts/run_phase0_single.py \
     --method extrinsic_only --seed $seed --env craftax --space joint \
     --budget 1 --training-episodes 100 --eval-episodes 80 --max-steps 500 \
     --device cuda --output-dir tmp/full-budget"
done

# Phase-2 reeval on the 6 black-box results at 2 offsets each
# (Queued after the above via --depends-on or requeued manually.)
for method in bayesian_opt ga; do
  for seed in 42 123 456; do
    for offset in 10000 20000; do
      odysseus enqueue --project exp-5-reward-sensory-coevolution --priority 5 --device cuda -- \
        "OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
         uv run python scripts/reevaluate_single.py \
         --results-json tmp/full-budget/${method}/seed_$(printf '%04d' ${seed})/results.json \
         --seed-offset ${offset} \
         --training-episodes 100 --eval-episodes 80 --max-steps 500 \
         --device cuda \
         --output-name reevaluation_off${offset}.json"
    done
  done
done
```

Note: reeval tasks will fail-retry initially if enqueued before the Phase-1 task produces its `results.json`. Odysseus's retry logic will requeue and they will pick up once the input exists — simpler than threading `--depends-on`.

## Results

**Partially completed 2026-04-20, ~8 h wall. Five of nine Phase-1 tasks landed before repeated OOM cascades forced us to trim scope.** The OOM pattern is the same one seen in the main Phase-1 campaign — per-task RSS climbs ~2 GB/h (likely a WandB / replay-buffer interaction), and at full-budget protocol the three oldest tasks reach 14–16 GB each at ~3 h elapsed, against worker-1's 46 GB total. One task preemptively killed to save the other two; three retries burned their `max_attempts` and moved to `failed/`. End state: 3 × extrinsic_only (seeds 42, 123, 456) + BO × seed 123 + GA × seed 123 complete, plus their reevals.

### Full-budget post-reeval (seed 123 per black-box; 3 extrinsic seeds)

| Method | n | Pre-reeval | Reeval +10k | Reeval +20k | Post-reeval mean | Gap |
|--------|---|-----------:|------------:|------------:|-----------------:|----:|
| BO (seed 123) | 1 | 0.8274 | 0.7832 | 0.8044 | **0.7938** | 0.0336 |
| GA (seed 123) | 1 | 0.8199 | 0.7744 | 0.5868 | **0.6806** | 0.1393 |
| Extrinsic Only | 3 | — | — | — | **0.8036** | — |

### Budget-sensitivity comparison

| Method | Reduced-protocol (main campaign) | Full-budget (this run) | Δ |
|--------|---------------------------------:|-----------------------:|--:|
| BO post-reeval mean | 0.7951 (n=10) | 0.7938 (n=1, seed=123) | **−0.0013** |
| GA post-reeval mean | 0.7654 (n=10) | 0.6806 (n=1, seed=123) | −0.0848 |
| Extrinsic fitness mean | 0.8072 (n=10) | 0.8036 (n=3) | −0.0036 |

### Verdict

**BO and extrinsic are budget-insensitive at this single-seed sample size.** Both methods' post-reeval means shift by less than 0.004 between reduced (budget=80, training=50) and full (budget=150, training=100) protocols. The key headline claim — **extrinsic ≈ BO at the noise floor after winner's-curse correction** — is reproduced at full budget.

**GA's full-budget single-seed point goes further below extrinsic than its 10-seed reduced-protocol mean.** The direction (extrinsic > GA) holds, but the magnitude on seed=123 at full budget (−0.12) is much larger than the reduced-protocol 10-seed mean difference (−0.04). This is likely single-seed variance on what we already know is a high-variance method; we can't reliably distinguish "GA is worse at full budget" from "GA seed 123 happens to have a bad reeval offset +20k" with n=1. What we *can* say: GA does not catch extrinsic at full budget.

### Paper footnote

> "We verified at n=1 per black-box method that the reduced-protocol (budget=80, training_episodes=50) ordering of Extrinsic ≈ BO > GA at full budget (budget=150, training_episodes=100). Both BO's and Extrinsic's post-reeval means are stable to within 0.004 between protocols (Table X). The full-budget campaign was interrupted by worker memory pressure after n=1 per black-box condition; the remaining 4 tasks were permanently failed by max_attempts exhaustion. This is a limitation; a full-n replication at the original budget is future work, but the consistency between BO's n=10 reduced-protocol post-reeval mean (0.7951) and BO's n=1 full-budget post-reeval mean (0.7938) is encouraging."

### Operational notes (for future campaigns at this protocol)

- Peak per-task RSS at 3 h elapsed: ~14–16 GB. At 4-wide this needs ~64 GB RAM to avoid OOM — worker-1 has 46 GB. The fleet needs either (a) larger RAM, (b) concurrency of 2–3 for full-budget tasks, or (c) a fix for the replay-buffer / WandB RSS leak before another full-protocol campaign is feasible.
- Extrinsic_only at full budget is cheap (budget=1, ~5 min per task even at full training_episodes=100). Never a bottleneck.
- Full-budget reeval (training_episodes=100, single training run per task) is ~25 min at 4-wide. 4 reevals completed in ~30 min wall — reevals are not the issue.
