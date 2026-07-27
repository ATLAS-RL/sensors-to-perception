# 2026-06-20_1030 slice01-ablation-clean

Clean, pre-registered re-run of the paired-vs-contiguous seeding ablation for paper
slice 01 (winner's-curse methodology), AAAI 2027. Supersedes the **retracted**
`2026-05-31_1430_tierb-paired-vs-contiguous-coverage` campaign, whose n=6 contest was
dominated by ~5.3 pp run-to-run non-determinism + ~12% DDQN collapse.

- **Pre-registration (LOCKED):** `../../../papers/01-main-winners-curse-methodology/2026-07-28_aaai-2027/preregistration.md`
- **Implementation plan:** same dir, `implementation-plan.md`.
- **Goal:** confirmatory equivalence (TOST, +/-2 pp) of the corrected winner's-curse gap
  under paired-offset vs contiguous six-seed reeval, at matched 6-run budget.

## Design (locked)

- Cell: 5-D reward x GA (Craftax-Classic). Candidates: top-5 by best_fitness =
  `2345, 5678, 0123, 6666, 8888` (`tmp/phase1-full/ga/seed_<NNNN>/results.json`).
- Arms (equal-n, fixes the tierb n=4 bug): paired `{10000,10001,10002,20000,20001,20002}`,
  contiguous `{10000,10001,10002,10003,10004,10005}`. Shared first three offsets isolate
  the seeding structure. Outputs: `abl_<arm>_<offset>.json` (distinct from retracted files).
- 60 retrains total (5 x 12). Budget: 100 train / 80 eval episodes, max 500 steps, device cuda.
- GPU-JAX (`JAX_PLATFORM_NAME=gpu`), pinned to worker-0 (`--exclude-worker ivantha-worker-1`;
  worker-1 lacks `jax[cuda12]`).

## Determinism gate (Phase 1)

Controls added in `exp1/utils/determinism.py` (`enable_determinism`): full seeding +
`torch.use_deterministic_algorithms(True, warn_only=True)` + cudnn deterministic/no-benchmark
+ `CUBLAS_WORKSPACE_CONFIG=:4096:8`. `reevaluate_single._seed_everything` delegates to it.

Acceptance: retrain `(seed_2345, offset 10001)` twice; require `|delta_fitness| < 0.5 pp`
(baseline 5.3 pp). Tasks: `2026-06-20_051413_af53b8` (a), `2026-06-20_051413_6eec4f` (b).

## Log

- 2026-06-20: campaign created. Code (Tasks 1-3) committed to exp-1 main
  (5d4dc0e determinism, 80714b5 driver, dfdb782 analysis); 8/8 unit tests green. Rsynced to
  workers. Determinism-gate runs a/b enqueued (priority 7, worker-0).
- 2026-06-20: **rsync incident.** First dispatch failed (FileNotFoundError on the genome): the
  `--exclude 'tmp/'` + `--delete` in `rsync_to_workers.sh` removed the workers' `tmp -> mount`
  symlink. Restored both workers' symlink; fixed the script (ATLAS-RL/odysseus#4). Re-dispatched.
- 2026-06-20: **determinism gate FAIL (pre-registered FAIL branch).** Two identical reevals of
  (seed_2345, offset 10001), GPU-JAX: a=0.8065, b=0.6745 -> |delta|=13.2 pp (worse than the 5.3 pp
  baseline). Confounded: b=0.6745 is a **collapse run** (< 0.70). Determinism flags (torch-side,
  `warn_only=True`) did not make training reproducible; suspects: GPU-JAX (XLA GPU) non-determinism,
  `warn_only` masking a non-deterministic op, unseeded replay buffer. Entering systematic isolation
  before choosing between a deeper determinism fix and the pre-registered robustness fallback.
- 2026-06-20: **root cause + determinism gate PASS.** Systematic-debugging found it: exp-0 `DQNAgent`
  built its replay buffer with no seed, so `np.random.default_rng(None)` sampled minibatches from OS
  entropy, independent of `np.random.seed()`. Evidence: zero torch determinism warnings (not a missing
  CUDA kernel) + same seed gave a collapse in one run, normal in another (unseeded randomness, not the
  seed). Fix (exp-0 3660a1f): seed the buffer from the seeded global RNG. Re-test, 4 identical reevals
  -> **bit-identical 0.7530483 (spread 0.0 pp, 0 collapses)**, GPU-JAX. Pre-registered Section-4
  FAIL-branch remediation ("inspect the replay buffer seeding; thread the seed in"), so within protocol.
  Determinism achieved; clearing Phase 3 dispatch.
- 2026-06-20: **ABLATION COMPLETE -- equivalence confirmed.** All 60 deterministic retrains done,
  0 failures. Pre-registered TOST (`analyze_ablation.py`, run once per the Section-6 stopping rule):
  per-candidate corrected gap **paired = 5.12 pp vs contiguous = 5.98 pp**; paired difference
  **d = -0.86 pp (90% CI [-1.35, -0.42])**, entirely inside the +/-2 pp margin -> **tost_equivalent =
  TRUE**. The CI excludes 0 (two-offset split gives a marginally smaller gap) but the difference is
  <1 pp and margin-internal. Collapse rate 10% (3/30 per arm), symmetric and reproducible under
  determinism. Shared seeds 10000/10001/10002 bit-identical across arms (per-seed determinism
  verified). Paired ~ contiguous at matched budget, as the tau^2~0 analysis predicts. Decision map ->
  keep paired-offset framing; Limitation 3 upgraded analytical -> analytical+confirmed.
  Results: `ablation_results.json`. Absolute gaps (5-6 pp) are smaller than the catalogue headline
  (~9 pp, n=15, non-deterministic GA winner) because these are the top-5 under deterministic training;
  the ablation is an arm comparison, not a headline re-derivation.
