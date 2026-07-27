# Tier-B paired-vs-contiguous coverage contest

| Field   | Value |
|---------|-------|
| Date    | 2026-05-31 |
| Campaign id | 2026-05-31_1430_tierb-paired-vs-contiguous-coverage |
| Project | exp-1-cross-space-optimizer-comparison (reward + sensory cells); exp-3-foveated-vision (fovea cell, BLOCKED) |
| Status  | **CLOSED 2026-05-31** — 721/721 done, 0 failures. Coverage contest **INCONCLUSIVE**: the paired-vs-contiguous gap is a small-n + catastrophic-DDQN-collapse + reeval-non-determinism artifact, not a recipe property (see Scrutiny verdict). Fovea cell = GPU-only worker-1 follow-up |
| Worker  | ivantha-worker-0 now (soft affinity `--prefer-worker ivantha-worker-0`); spills to ivantha-worker-1 later |

## Why

Closes the disclosed gap flagged in §2.3 of the TMLR slice-02 winner's-curse paper (`papers/02-main-winners-curse-methodology/`). The ICML-workshop reviewers (reviewer handles 85AP / kWix) asked for an empirical paired-vs-contiguous *necessity* contest: a head-to-head that shows whether the cheap paired-offset gap estimator is actually required, or whether a naive contiguous block of fresh seeds recovers the same winner's-curse correction at the same cost.

The paper's §2.3 currently carries only the analytical `\tau^2 = 0` argument plus the 3-candidate 30-seed ground-truth spot-check from `runs/2026-05-07_09-02_019-phase1-ga-groundtruth-30seed/`. This campaign promotes that spot-check to a proper contest: three reeval *arms* (paired / contiguous / ground-truth) over the full top-10 GA candidates in each of the reward and sensory design spaces, so the paired-vs-contiguous comparison has cell-level n rather than a 3-point anecdote.

## Hypothesis

In the measured `\tau^2 ~ 0` regime (between-seed variance of the optimisation-noise gap is statistically indistinguishable from zero, which is what the §2.3 analytic argument and the existing 30-seed spot-check both indicate), a **contiguous** block of fresh seeds should match the **paired**-offset estimator candidate-for-candidate. The contiguous arm therefore is not *wrong* in this regime, just unnecessary; paired's distinct value is that it *certifies* `\tau^2` (it pins the per-candidate offset by construction), which contiguous cannot do without paying the full ground-truth cost. The 30-seed ground-truth arm is the referee that both cheaper arms are scored against.

Concretely we expect, per candidate: paired-gap CI and contiguous-gap CI both bracket the 30-seed ground-truth gap, with no systematic paired-vs-contiguous separation. A failure (contiguous and paired disagree, or one fails to bracket ground-truth) would itself be the publishable result, overturning the `\tau^2 ~ 0` assumption.

## Design

3 cells x 10 candidates x 3 arms. Each arm is a set of fresh-seed reevaluations of a fixed, already-optimised genome; the **gap** an arm reports is `search_fitness - reeval_fitness` (winner's-curse drop). Candidate selection is **top-10 by raw search fitness** in every cell, which is the apples-to-apples choice for a coverage contest (it mirrors how the paper's catalogue ranks; it does *not* hand-pick a post-correction winner).

### Cell A — reward, GA, 5-D reward-weight space (`exp-1`)

- Genome source: `tmp/phase1-full/ga/seed_<NNNN>/results.json`, key `best_chromosome` (nested `genes`: 5 reward-weight genes; `space` field is null and defaults to the reward-weight evaluator). Verified on disk.
- Top-10 by `best_fitness` (verified on disk): 2345 (.8313), 5678 (.8280), 0123 (.8269), 6666 (.8265), 8888 (.8258), 4567 (.8234), 9999 (.8228), 1234 (.8200), 3456 (.8176), 0789 (.8137).

### Cell B — sensory, GA, 13-D sensory-schedule space (`exp-1`)

- Genome source: `tmp/phase2/ga/seed_<NNNN>/results.json`, key `best_chromosome` (nested `genes`: 13 sensory-schedule genes; `space = sensory_schedules`). `reevaluate_single.py` auto-selects the `SensoryScheduleEvaluator` from the payload `space` field, so it is gene-count agnostic. Verified on disk.
- All 10 Phase-2 GA search seeds are the top-10 (verified on disk): 0007 (.8354), 0099 (.8347), 1618 (.8315), 0042 (.8311), 1337 (.8308), 0314 (.8299), 2026 (.8288), 0123 (.8286), 0456 (.8272), 0789 (.8269).

### Cell C — fovea, BO-TPE, 4-D (`exp-3`) — BLOCKED, 0 runs

- Genome source would be `tmp/phase2/trials.jsonl` (48 BO-TPE trials; top-10 by fitness verified). Caveat: the project's documented post-correction true winner (trial 9) is only fitness-rank #4, and the apparent #1 (trial 48) drops ~14 pp under reeval; a coverage contest still uses the fitness-ranked top-10 for apples-to-apples symmetry with cells A/B.
- **Not dispatchable in this campaign.** exp-3 has only a single-candidate trial-9 retrain (`scripts/run_seedbump_trial9.py`); there is no 10-candidate top-k retrain, no `+10000..+10005` contiguous-block or `+30000..+30029` ground-truth layout, and its trainer emits a `results.json` with `eval_success_rate` (no flat `gap` field) rather than the flat reeval JSON the contest reader consumes. Unblocking requires (a) a new `scripts/run_fovea_reeval_topk.py` in exp-3, (b) the exp-3 worker-1 config pin reconciled, and (c) a fovea -> flat-reeval-JSON adapter (`gap = search_fitness - reeval_fitness`). Tracked here as a known gap; cells A and B carry the contest in the meantime.

### Seed-offset bookkeeping

Offset families are disjoint by construction so arms never collide: paired uses the `+10000 / +20000` mirror pair and its `+1/+2` neighbours; contiguous owns the `+10000..+10005` block (written to its own `contiguous_offset_<off>.json` files to avoid cross-arm coupling, even where an offset numerically coincides with a paired file); ground-truth owns `+30000..+30029`. "Reused" means the JSON already exists on disk and the analysis reader consumes it directly; "new" means a fresh reeval this campaign.

| Cell | Arm | Offsets | seeds/cand | new runs | reused | on-disk status (verified) |
|------|-----|---------|-----------:|---------:|-------:|----------------------------|
| reward (5-D GA) | paired | +10000 (`reevaluation.json`), +20000 (`reevaluation_b.json`), +10001/+10002 (`paired_offset_*`), +20001/+20002 (`paired_offset_*`) | 6 | 0 | 60 | all 6 present for all 10 candidates |
| reward (5-D GA) | contiguous | block +10000..+10005; +10000/+10001/+10002 reused by analysis, only +10003/+10004/+10005 NEW -> `contiguous_offset_<off>.json` (file-exists skip) | 6 | 30 | 30 | 0 contiguous files on disk yet (genuinely net-new) |
| reward (5-D GA) | groundtruth | 30 seeds +30000..+30029 -> `groundtruth_seed_<OFFSET>.json` | 30 | 240 | 60 | COMPLETE for seed_2345 + seed_1234 (30 each); other 8 have 0 -> 8 x 30 = 240 new |
| sensory (13-D GA) | paired | +10000 (`reevaluation.json`), +20000 (`reevaluation_b.json`) on disk; backfill +10001/+10002/+20001/+20002 to reach n=6 | 6 | 40 | 20 | only n=2 on disk per candidate; n=6 backfill NEVER run for sensory (see Note) |
| sensory (13-D GA) | contiguous | block +10000..+10005; only +10000 on disk; +10001..+10005 all NEW -> `contiguous_offset_<off>.json` | 6 | 50 | 10 | 0 contiguous files on disk yet |
| sensory (13-D GA) | groundtruth | 30 seeds +30000..+30029 -> `groundtruth_seed_<OFFSET>.json` | 30 | 300 | 0 | no groundtruth arm exists for sensory -> entirely net-new |
| fovea (4-D BO-TPE) | paired / contiguous / groundtruth | BLOCKED (no top-k retrain machinery, no flat-reeval adapter) | 0 | 0 | 0 | not dispatchable this campaign |

New-run totals: reward 270 (0 paired + 30 contiguous + 240 groundtruth); sensory 390 (40 paired + 50 contiguous + 300 groundtruth); fovea 0. **Campaign total: 660 new reevaluations** across the two dispatchable cells, plus 240 reused reward + sensory reused as tabulated.

**Note — sensory paired is NOT 0-new (corrects the design brief).** The brief assumed the sensory paired arm was already on disk at n=6 ("reuse, 0 new"). On-disk verification shows each sensory candidate has only `reevaluation.json` (+10000) and `reevaluation_b.json` (+20000), i.e. n=2; the `+10001/+10002/+20001/+20002` backfill that exists for the *reward* cell was never run for the sensory cell (0 `paired_offset_*.json` present). To keep the sensory paired arm comparable to the reward n=6 paired arm, this campaign backfills those 4 offsets (40 new). If the contest deliberately scores the sensory paired arm at n=2, that backfill block can be dropped, but then reward (n=6) vs sensory (n=2) becomes an uncontrolled confound; the scaffold defaults to the n=6-comparable plan and flags the choice.

## Dispatch

All GPU work goes through `odysseus` (root `../../CLAUDE.md`). Soft worker affinity `--prefer-worker ivantha-worker-0` so the contest runs on worker-0 now and spills to worker-1 later; **never** `--exclude-worker ivantha-worker-1` (that would ban worker-1 permanently). All tasks share the campaign id `2026-05-31_1430_tierb-paired-vs-contiguous-coverage` so `odysseus logs --campaign ...` multiplexes the whole contest. Contiguous + paired-backfill at `--priority 6`; ground-truth (the long tail) at `--priority 4`. `seeds/` per-task directories are created by odysseus + the trainer on first run; not pre-created here.

The per-cell enqueue commands are staged verbatim in `tasks.txt`, marked **DISPATCH AFTER GREEN SMOKE**. Each command's `{seed}` is a 0-based index that the driver maps to a concrete `(candidate, offset)` pair; the driver writes one flat reeval JSON per `(candidate, offset)` and short-circuits on file existence.

**Driver status (resolved 2026-05-31):** every enqueue command invokes `scripts/enqueue_tierb_reeval.py` — the index -> `(candidate, offset)` mapper + per-offset flat-JSON writer + file-exists skip. It is now **present and verified** (syntax-checked; `--list` mapping, file-exists skip, and non-zero-exit error paths all confirmed by the prep workflow). The remaining gate before the full sweep is a green single-index contiguous smoke (one index per dispatchable cell on worker-0). The fovea cell (exp-3) is separately blocked as described in Cell C.

## Contracts

How the dispatch satisfies the three workspace contracts (root `../../CLAUDE.md`); the driver `scripts/enqueue_tierb_reeval.py` must honour them by construction:

1. **Dashboard progress (reeval pattern — flat bar, accepted).** Unlike the exp-1 *search* path (which logs per-eval via `exp1/utils/wandb_progress.py`), the *reeval* path (`reevaluate_single.py`) does not wire WandB, so the dashboard percent-bar/ETA stays flat for these tasks. This matches the closed `runs/2026-05-07_09-02_019-phase1-ga-groundtruth-30seed/` anchor and is accepted, not a regression: each reeval is a single short DDQN train+eval (well under the 30-min incremental-checkpoint threshold), and task state (queued -> running -> done/failed) plus the `[reeval] ... gap=...` stdout are visible via `odysseus log`. If a live per-task bar is later wanted, add an `atlas_commons.runtime.ProgressWriter` sidecar to `reevaluate_single.py` (out of scope for this contest).
2. **Resume on restart.** Per-offset output paths are deterministic: `contiguous_offset_<off>.json`, `paired_offset_<off>.json`, `groundtruth_seed_<off>.json` under the candidate's existing `tmp/<phase>/ga/seed_<NNNN>/` dir. The driver short-circuits if the target file exists, which is what makes the 240 groundtruth-skip (for seed_2345/seed_1234) and any `enqueue-seeds` re-run idempotent. Reevals are short (< 30 min), so no mid-run checkpoint is needed; a SIGTERM-and-requeue from preemption simply re-runs the offset.
3. **Retry-safe failure.** Any deterministic failure surfaces as a clean non-zero exit; odysseus exponential backoff handles transients. The driver must not swallow exceptions.

## Validation first

Before the full 660-run dispatch: with `scripts/enqueue_tierb_reeval.py` in place, run a single-index contiguous smoke on each dispatchable cell (one index for reward, one for sensory) on worker-0 and confirm (a) the task lands in `done/` with exit code 0, (b) the flat reeval JSON is written with a `gap` field, (c) re-invoking the same index short-circuits with `[skip]`. (Per the contract note above, the dashboard bar stays flat for these reeval tasks; verify via task state + `odysseus log` stdout, not a live `_step`.) Only after that green smoke do the `tasks.txt` commands dispatch. Short validation precedes full-length per the workspace rule.

## Expected GPU-hours and wall-clock

Calibrated from `runs/2026-05-07_09-02_019-phase1-ga-groundtruth-30seed/`: ~460 MB/task, ~30 min for 90 reward reevals at 2->6 concurrency, ~4 GPU-h. Scaling linearly:

- Reward new runs (270): ~12 GPU-h; ~1.5 h wall on worker-0 at ~6 concurrent (sensory reevals carry the foveation/observation wrapper and may run marginally slower).
- Sensory new runs (390): ~18 GPU-h; ~2.5 h wall.
- Campaign total (660 new): ~30 GPU-h; roughly 4-5 h wall on worker-0 alone, less once it spills to worker-1. Ground-truth at priority 4 trails the priority-6 contiguous/paired-backfill arms.

These are estimates pending the validation smoke, which will give a real per-reeval wall time to re-scale against.

## Status: CLOSED 2026-05-31 (721/721 done, 0 failures; results below)

**Dispatch gotcha (2026-05-31):** worker-0 keeps a *local* code copy under `/home/ivantha/projects/exp-1-cross-space-optimizer-comparison/` (only `tmp/` is symlinked to the Mac SMB mount), so new scripts must be rsync'd to the worker before dispatch — the odysseus pre-flight correctly rejected the first enqueue ("script not found") until `scripts/enqueue_tierb_reeval.py` was synced. `reevaluate_single.py` was already byte-identical. worker-1 was unreachable at dispatch time (offline; "available later"); it must be code-synced before it picks up spillover.

### Smoke + dispatch log (2026-05-31)

- **Validation smoke (GREEN).** reward contiguous idx0 (seed_2345, reeval_seed +10003): orig 0.8313 -> reeval 0.6522, **gap +0.179**. sensory contiguous idx0 (seed_0007, reeval_seed +10001): orig 0.8354 -> reeval 0.7869, **gap +0.049**. Both exit 0 on worker-0, ~61 s/run, flat reeval JSON with the `gap` field written under `tmp/<phase>/ga/seed_<NNNN>/contiguous_offset_<off>.json` (on the Mac via the `tmp/` mount symlink).
- **Full 2-cell sweep dispatched.** 718 odysseus tasks (~658 net-new after the driver `[skip]`s the 60 on-disk reward-GT seeds + the 2 smoke seeds), all `--prefer-worker ivantha-worker-0`, shared campaign id. Contiguous + paired-backfill at p6 (admit first), ground-truth at p4 (trails). Measured ~61 s/run x 4 worker-0 slots => ~3 h wall on worker-0 alone; faster once worker-1 is online + code-synced and soft-affinity spillover begins.
- **GPU tuning (2026-05-31).** worker-0 was under-fed at 4 slots (GPU compute ~55%, VRAM 8%, load 6/32 - the bottleneck is CPU env-stepping between GPU bursts). Raised worker-0 `max_per_worker` 4 -> 8 in `~/.odysseus/config.yaml` and restarted the daemon (running tasks survived; 0 new failures). At 8 slots: GPU compute **~93%**, VRAM 15% (3.8 GB), load 8/32, 83 C - GPU-bound and well-utilised, with VRAM/CPU/thermal headroom intact. Held at 8 (GPU saturates here; more slots only queue work + raise temp). **RESTORE worker-0 to 4 after the campaign drains** so a future heavy full-training run does not OOM at 8-wide.
- **GPU-only env validated, deferred to future (2026-05-31).** On user request, validated running Craftax/JAX on the GPU too (not just the DDQN): installed `jax[cuda12]==0.9.2` on worker-0, ran a one-off `gpujax_smoke` task (exit 0, valid gap). Crash-safe (748 MiB/proc, no OOM) but ~3.3x slower per task (200s cold/contended vs 61s CPU-env), since the GPU is inefficient at single-env Craftax stepping. Per user decision, **this campaign finishes on CPU-env**; GPU-only applies to future work (fovea cell, worker-1). Recipe + standing preference: memory `feedback_gpu_only_training`. (Scratch `gpujax_smoke.json` removed; `jax[cuda12]` retained on worker-0.)
- **Analysis (post-sweep).** `uv run --no-sync python scripts/analyze_tierb_coverage.py --cell both --json runs/2026-05-31_1430_tierb-paired-vs-contiguous-coverage/coverage_results.json` -> per-cell + pooled paired-vs-contiguous coverage rate and 95%-CI width vs the 30-seed ground truth.

## Results (2026-05-31)

Closed: 721/721 tasks done, **0 failures**, on the CPU-env (DDQN-on-GPU) setup; ~2.5 h wall on worker-0 at 8 slots. Canonical numbers: `coverage_results.json`.

Coverage contest = fraction of the 10 candidates per cell whose 6-seed reeval 95% bootstrap CI brackets the 30-seed ground-truth gap mean, plus mean CI width:

| Cell | Paired (3+3 split) coverage / width | Contiguous (block) coverage / width |
|------|------------------------------------:|------------------------------------:|
| reward (paired n=6 vs contiguous n=4\*) | 40% / 5.66 pp | 60% / 7.40 pp |
| sensory (both n=6 — clean) | 40% / 3.73 pp | 80% / 7.46 pp |
| **pooled (n=20)** | **40% / 4.69 pp** | **70% / 7.43 pp** |

\*Reward contiguous is n=4 (the +10001/+10002 reads exist only as `paired_offset_*` files, not `contiguous_offset_*`), so the equal-6-seed-budget comparison is clean only for the **sensory** cell; the direction holds in both.

**Headline (provisional) — RETRACTED 2026-05-31, see Scrutiny verdict below.** The paired-offset split yields **narrower but over-confident** intervals that **under-cover** the ground truth (40% pooled), while simple contiguous reseeding covers **better** (70%). This runs *against* the §2.3 "paired structure is necessary / equivalent" framing: empirically, contiguous reseeding is at least as good for interval coverage. Both 6-seed recipes under-cover the 30-seed reference, consistent with the paper's own synthetic result that calibrated recovery needs ~30 seeds.

**Caveats before this goes near the paper.** (1) n=10 candidates/cell -> wide binomial uncertainty on the coverage %. (2) The paired arm uses a stratified *paired* bootstrap (narrower by construction); its under-coverage could be partly a CI-method artifact, not purely a property of the recipe -- needs methodological scrutiny. (3) Reward n-confound above. (4) Single campaign. The requested empirical head-to-head is now *done*; interpretation needs a careful pass before reframing §2.3.

### Scrutiny verdict (2026-05-31): headline RETRACTED

A method + raw-data audit (the `analyze_tierb_coverage.py` CI code + a per-seed value dump) shows the "contiguous covers better" headline does NOT hold; the contest cannot adjudicate paired vs contiguous at this n. Both arms use the *identical* bootstrap (caveat 2's "stratified paired bootstrap" guess was wrong -- no method artifact). The real drivers:

- **Reeval is non-deterministic at fixed seed.** The same `(candidate, reeval_seed)` rerun as `paired_offset_*` vs `contiguous_offset_*` differs by **5.3 pp mean, 34 pp max** (n=20 shared +10001/+10002 seeds) -- CUDA/training non-determinism. The protocol's seeds are not reproducible; "shared" offsets across arms are really independent reruns.
- **~12% of DDQN reevals catastrophically collapse** (fit 0.48-0.70 vs the normal 0.78-0.82): **13** such runs in the paired arm, **15** in contiguous (~equal), placed randomly across candidates/arms.
- **At n=6, one or two collapse runs dominate an arm's bootstrap CI width** -> wider CI -> mechanically higher coverage. Sensory's "contiguous 80% vs paired 40%" tracks contiguous randomly getting more collapses there (7 vs 3); reward is the opposite (paired 10 vs contiguous 8) and is also confounded by contiguous n=4. So which arm "covers better" is noise placement, not recipe.

**Conclusion:** the n=6 coverage contest is dominated by collapse-run noise + reeval non-determinism; it neither confirms nor refutes §2.3, and the headline must NOT enter the paper. Two findings here ARE real and paper-relevant (belong in the noise-model discussion): the reeval pipeline is non-deterministic (~5.3 pp/seed) and ~12% of DDQN reevals collapse. A credible contest needs (a) many more seeds so collapses don't dominate, (b) deterministic training (`torch.use_deterministic_algorithms`) or explicit collapse-run handling, (c) the reward contiguous +10001/+10002 filled in for a clean equal-n budget.

### Folded into the TMLR paper (2026-06-01, write-only honesty pass, Option A; no new training)

The two real findings are now disclosed in slice-02 `papers/02-main-winners-curse-methodology/2026-06_tmlr/main.tex`:

- **Non-determinism (~5 pp mean, 34 pp max).** Added to §2.1 `sec:protocol-bias` as the empirical noise floor and the motivation for averaging over fresh seeds + reporting a bootstrap interval; also flagged as corroborating the `r = -0.07` cross-offset independence.
- **~12% collapse mode.** Added to §Limitations `sec:limitations` (justifies the nonparametric bootstrap over a normal-theory CI; named as the source of the wide per-candidate spreads, e.g. the fovea `-4.0` to `+22.7` pp range), and used to sharpen the synthetic Caveats (`app:synthetic`: the Gaussian model is optimistic about the lower tail).
- **This pilot.** One qualitative sentence in §2.3 `sec:necessity` corroborating the existing "too small to adjudicate a coverage contest" claim. No released p-value enters the paper (the McNemar `p ~ 0.07` stays in this run record only).

**Headline-safety check (no paper number changes).** Every CI in the paper is the stratified paired bootstrap over the *raw per-seed reeval reads* (`main.tex` §2.6 `sec:protocol-stats` + appendix `app:bootstrap`; `paired-offset-reevaluation/scripts/bootstrap_gap_cis.py` -> `figures/exp6_wc_gap_cis.csv`). Because the bootstrap resamples the raw reads, the non-determinism and the collapse runs are already inside every reported interval, so the headline `Reward x GA +8.8 [+5.9, +12.3]` is unchanged. The determinism fix (`torch.use_deterministic_algorithms`) + a fresh equal-n empirical contest are deferred (Option B/C) until a reviewer demands the head-to-head.
