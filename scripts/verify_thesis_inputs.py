#!/usr/bin/env python3
"""verify_thesis_inputs.py — check this release carries what the thesis cites.

This answers a different question from ``verify_snapshot.sh``, and the
difference is the reason this script exists.

``verify_snapshot.sh`` proves the release equals ``git archive`` of each source
repository plus a declared patch set. That is a faithfulness check, and it is
structurally blind to anything the source repositories left *untracked*: if a
development repo's ``.gitignore`` excluded evidence the thesis cites, the
export never carried it, the release never had it, and the diff was clean.
Exactly that happened. Four trees the thesis names as evidence were missing
from a published snapshot, and snapshot verification passed anyway:

  * Strand B.1's 277 per-seed metric pairs (``runs/*/**/seeds/`` was ignored),
  * Strand B.2's 120 per-seed metric pairs (same rule),
  * Strand A's outer-loop search records (``tmp/`` was ignored), which are the
    sole input to the exp-1 row of the thesis compute manifest,
  * Strand C's per-trial phase records (``tmp/`` again), the sole input to
    every reported Strand C table.

The fourth is the instructive one, because this script was already running and
still passed: it asserted nothing about Strand C, so the gap sat behind a green
check until the thesis reproduction package mapped each reported table to its
producing campaign and the Strand C row had nothing to point at. A coverage
list only covers what someone thought to put in it. When adding a claim to the
thesis, add its evidence here in the same change.

So this script asserts *presence*, from a list keyed to what the thesis
actually cites, and it fails loudly when something named there is absent. Run
both: faithfulness and coverage are not the same property.

Usage:  python3 scripts/verify_thesis_inputs.py
Exit:   0 = every required input is present at the expected scale
        1 = at least one required input is missing or short
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Per-seed evidence: (release dir, thesis label, expected metadata, expected
# results). Counts are of files under `runs/**/seeds/*/`, which is what the
# compute manifest walks, and every expected value below was read back from
# the corresponding development repository under that same glob. They are not
# targets chosen to make this script pass. The seed counts printed by
# `analysis/compute-manifest/build_compute_manifest.py` are the independent
# cross-check: its AUTO totals equal the metadata column here.
#
# A study that wrote no per-seed directories carries zeros and is checked
# through NAMED_ARTIFACTS instead; the zero is recorded rather than omitted so
# that "no per-seed dirs" stays an asserted fact about that study, not an
# absence a future export could reproduce silently.
SEED_EVIDENCE = [
    (
        "experiments/strand-a-reward/exp-0-ga-optimized-reward-weights",
        "Strand A (exp-0 GA reward-weight pilot)",
        41,
        41,
    ),
    (
        "experiments/strand-a-reward/exp-1-cross-space-optimizer-comparison",
        "Strand A (exp-1 cross-space optimiser comparison)",
        0,
        177,
    ),
    (
        "experiments/strand-b1-prescribed",
        "Strand B.1 (prescribed foveation + power campaign)",
        277,
        277,
    ),
    (
        "experiments/strand-b1-crossenv",
        "Strand B.1 transfer (Crafter cross-environment)",
        45,
        45,
    ),
    ("experiments/strand-b2-emergent", "Strand B.2 (emergent foveation)", 120, 120),
    (
        "experiments/strand-b3-sensory",
        "Strand B.3 (progressive sensory development)",
        454,
        444,
    ),
    (
        "experiments/strand-b4-cfs",
        "Strand B.4 (cortical-frequency scaffolding)",
        638,
        636,
    ),
    ("experiments/strand-c-coevo", "Strand C (reward x sensory coevolution)", 0, 0),
    ("experiments/thread-t-reeval", "Thread T (paired-offset reevaluation)", 0, 0),
]

# Artifacts the thesis names by path. Each entry is (path, why it is cited).
# `min_files` is used when the path is a directory whose contents matter.
NAMED_ARTIFACTS = [
    (
        "scripts/check_reward_paths.py",
        "Strands A and C reward configuration and replay fixture",
        0,
    ),
    (
        "experiments/strand-b1-prescribed/trial9_cohorts.csv",
        "B.1 run-level Trial 9 selection, extension and control records",
        0,
    ),
    (
        "experiments/strand-b1-prescribed/scripts/trial9_cohorts.py",
        "B.1 cohort reconstruction and independent fresh comparison",
        0,
    ),
    (
        "experiments/strand-b1-prescribed/runs/2026-04-17_07-39_003-phase2-hp-search/trials.jsonl",
        "B.1 Bayesian-optimisation search log (appendix compute manifest, hyperparameters)",
        0,
    ),
    (
        "experiments/strand-b1-prescribed/PLAN.md",
        "B.1 phase budgets and planned reassessment rate (appendix compute manifest)",
        0,
    ),
    (
        "experiments/strand-b1-prescribed/tmp/phase3/commands.txt",
        "B.1 Phase-3 command set, 30 emitted commands (appendix compute manifest)",
        0,
    ),
    (
        "experiments/strand-b1-prescribed/scripts/gen_phase3_commands.py",
        "script that emitted the B.1 Phase-3 command set",
        0,
    ),
    (
        "experiments/strand-b1-prescribed/runs/PREREGISTRATION-2026-06-19-corl-nbump.md",
        "B.1 registered H1 stopping rule (36/36)",
        0,
    ),
    (
        "experiments/strand-b1-prescribed/runs/PREREGISTRATION-2026-07-12-prescribed-vs-learned-power.md",
        "B.1 prescribed-versus-learned power preregistration",
        0,
    ),
    (
        "experiments/strand-b1-crossenv/runs/2026-06-20_01-40_slice02-crafter-crossenv/PREREGISTRATION.md",
        "B.1 cross-environment transfer preregistration",
        0,
    ),
    (
        "experiments/strand-a-reward/exp-1-cross-space-optimizer-comparison/tmp",
        "Strand A search, paired-offset reevaluation, and Crafter aggregation records",
        1699,
    ),
    (
        "analysis/strand-b1/per_seed_success.csv",
        "B.1 per-seed success data behind the registered H1 result",
        0,
    ),
    (
        "analysis/strand-b1/stats_results.json",
        "B.1 machine-readable statistics record cross-checked by perrung_stats.py",
        0,
    ),
    (
        "analysis/strand-b1/perrung_stats.py",
        "B.1 statistics regeneration script (thesis appendix, regeneration scripts)",
        0,
    ),
    (
        "analysis/compute-manifest/build_compute_manifest.py",
        "compute-manifest regeneration script (thesis appendix, regeneration scripts)",
        0,
    ),
    (
        "analysis/transform-overhead/build_transform_overhead.py",
        "transform-overhead regeneration script (thesis appendix, regeneration scripts)",
        0,
    ),
    (
        "analysis/transform-overhead/transform_overhead.csv",
        "transform-overhead audit trail, one row per measured group",
        0,
    ),
    (
        "analysis/strand-b3/build_transient_trajectory.py",
        "B.3 checkpoint-trajectory figure-data regeneration script",
        0,
    ),
    (
        "analysis/strand-b3/evaluation-b3-transient-trajectory-meta.json",
        "B.3 checkpoint-trajectory input manifest and bootstrap specification",
        0,
    ),
    (
        "analysis/figure-data",
        "checked-in tabular inputs behind thesis figures and evidence-state checks",
        25,
    ),
    (
        "analysis/figure-data/plan34_winners_curse.csv",
        "final audited winner's-curse plot input",
        0,
    ),
    (
        "analysis/figure-data/thread_t_candidate_ledger.csv",
        "98-row candidate-level audit trail behind the Thread T catalogue",
        0,
    ),
    (
        "analysis/figure-data/strand_a_fresh_run_vectors.csv",
        "Strand A fresh-run vectors used by the paired-offset analysis",
        0,
    ),
    (
        "experiments/strand-c-coevo/scripts/analyze_h3_power.py",
        "Strand C superseded H3 power analysis, retained for provenance",
        0,
    ),
    # Strand C writes no per-seed directories, so SEED_EVIDENCE records it as
    # (0, 0) and this entry is the assertion that actually guards the study.
    # Without it the study's evidence could vanish and both checks stay green,
    # which is what happened until the thesis reproduction package was written.
    (
        "experiments/strand-c-coevo/tmp",
        "Strand C per-trial phase records, sole input to every reported Strand C table",
        543,
    ),
    (
        "experiments/thread-t-reeval/data/real_xgboost",
        "metrics-only two-offset inputs for the twelve real-XGBoost catalogue cells",
        241,
    ),
    (
        "common/src/atlas_commons/runtime/seed_lists.py",
        "canonical seed lists named by the thesis reproduction package",
        0,
    ),
    (
        "tools/odysseus",
        "job dispatcher named by the implementation chapter and reproduction package",
        101,
    ),
    (
        "scripts/verify_snapshot.sh",
        "snapshot faithfulness check named by the thesis reproduction package",
        0,
    ),
    ("scripts/verify_locks.sh", "release lock-consistency check", 0),
]

# Release-wide record counts the thesis reproduction package states in print.
# Each entry is (label, expected minimum, glob patterns). Strand A nests one
# level deeper than the other studies, so most forms need two patterns.
#
# These exist because a count printed in a thesis table is a claim like any
# other. NAMED_ARTIFACTS guards individual paths and SEED_EVIDENCE guards
# per-study scale, but neither can catch a stated release-wide total drifting
# away from the release it describes.
CAMPAIGN_EVIDENCE = [
    # Strand B.1
    (
        "experiments/strand-b1-prescribed/runs/2026-04-17_06-46_002-phase1-gaze-comparison",
        "B.1 Phase-1 gaze-policy comparison",
    ),
    (
        "experiments/strand-b1-prescribed/runs/2026-04-17_12-30_004-phase3-reeval",
        "B.1 Phase-3 reassessment",
    ),
    (
        "experiments/strand-b1-prescribed/runs/*_corl-seed-bump-*",
        "B.1 registered H1 and sensitivity waves",
    ),
    (
        "experiments/strand-b1-crossenv/runs/2026-06-20_01-40_slice02-crafter-crossenv",
        "B.1 Crafter transfer",
    ),
    (
        "experiments/strand-b1-crossenv/runs/2026-07-12_11-45_fixedcentre-recentre",
        "B.1 Crafter corrected-centre arm",
    ),
    # Strand B.2
    (
        "experiments/strand-b2-emergent/runs/2026-04-17_17-25_003-phase1-mask-comparison",
        "B.2 Phase-1 mask comparison",
    ),
    (
        "experiments/strand-b2-emergent/runs/2026-04-17_20-10_005-phase3-reeval",
        "B.2 registered Phase-3 result",
    ),
    (
        "experiments/strand-b2-emergent/runs/2026-05-21_17-38_corl-beta-enlargement",
        "B.2 selected-arm sensitivity",
    ),
    # Strand B.3
    (
        "experiments/strand-b3-sensory/runs/2026-03-05_*_clean-transition-step8",
        "B.3 confirmation, step 8",
    ),
    (
        "experiments/strand-b3-sensory/runs/2026-03-05_*_clean-transition-step9",
        "B.3 confirmation, step 9",
    ),
    (
        "experiments/strand-b3-sensory/runs/2026-03-05_*_clean-transition-step10",
        "B.3 confirmation, step 10",
    ),
    (
        "experiments/strand-b3-sensory/runs/2026-03-06_04-30_clean-transition-final",
        "B.3 confirmation, final",
    ),
    (
        "experiments/strand-b3-sensory/runs/2026-04-16_04-52_plan5-a1-progwd-100k",
        "B.3 long-horizon variance sequence",
    ),
    # Strand B.4
    (
        "experiments/strand-b4-cfs/runs/2026-04-18_15-40_001-phase1-main",
        "B.4 Phase-1 results",
    ),
    (
        "experiments/strand-b4-cfs/runs/2026-04-19_01-30_001-phase3-reeval-top5",
        "B.4 Phase-3 rank re-ordering, first offset",
    ),
    (
        "experiments/strand-b4-cfs/runs/2026-04-19_04-38_001-phase3-reeval-top5",
        "B.4 Phase-3 rank re-ordering, second offset",
    ),
    # Strand A
    (
        "experiments/strand-a-reward/exp-1-cross-space-optimizer-comparison/runs"
        "/2026-04-15_05-50_009-phase1-analysis-n10",
        "A search-phase ranking",
    ),
    (
        "experiments/strand-a-reward/exp-1-cross-space-optimizer-comparison/runs"
        "/2026-04-15_03-50_008-phase1-reeval",
        "A search-to-fresh gap, first offset",
    ),
    (
        "experiments/strand-a-reward/exp-1-cross-space-optimizer-comparison/runs"
        "/2026-04-15_06-00_011-phase1-reeval-b",
        "A search-to-fresh gap, second offset",
    ),
    (
        "experiments/strand-a-reward/exp-1-cross-space-optimizer-comparison/runs"
        "/2026-04-17_05-00_014-phase1-analysis-final",
        "A fresh-run ranking",
    ),
    (
        "experiments/strand-a-reward/exp-1-cross-space-optimizer-comparison/runs"
        "/2026-04-19_10-32_015-phase2-schedules-n10-worker0",
        "A Phase-2 fresh-run ranking",
    ),
    # Strand C
    (
        "experiments/strand-c-coevo/runs/2026-04-18_15-10_002-phase1-joint-campaign",
        "C unmatched contrasts and sum-of-squares projection",
    ),
    (
        "experiments/strand-c-coevo/runs/2026-04-20_00-30_003-phase2-reeval",
        "C post-selection gaps and fresh-run order",
    ),
    (
        "experiments/strand-c-coevo/runs/2026-04-20_03-00_004-phase3-factorial",
        "C factorial substitutions",
    ),
    ("experiments/strand-c-coevo/tmp/phase1", "C Phase-1 per-trial records"),
    ("experiments/strand-c-coevo/tmp/phase1-analysis", "C Phase-1 analysis outputs"),
    ("experiments/strand-c-coevo/tmp/phase2-analysis", "C Phase-2 analysis outputs"),
    ("experiments/strand-c-coevo/tmp/phase3-analysis", "C Phase-3 analysis outputs"),
    (
        "experiments/strand-c-coevo/tmp/phase3-factorial",
        "C factorial per-trial records",
    ),
]

GLOB_EVIDENCE = [
    (
        "resolved per-campaign configurations",
        81,
        [
            "experiments/*/runs/*/config.yaml",
            "experiments/strand-a-reward/*/runs/*/config.yaml",
        ],
    ),
    (
        "per-campaign environment locks",
        80,
        [
            "experiments/*/runs/*/env.lock",
            "experiments/strand-a-reward/*/runs/*/env.lock",
        ],
    ),
    (
        "campaign narratives",
        92,
        ["experiments/*/runs/*/run.md", "experiments/strand-a-reward/*/runs/*/run.md"],
    ),
    (
        "per-study repository locks",
        9,
        ["experiments/*/uv.lock", "experiments/strand-a-reward/*/uv.lock"],
    ),
    (
        "per-seed record directories",
        1752,
        [
            "experiments/*/runs/*/seeds/*",
            "experiments/strand-a-reward/*/runs/*/seeds/*",
        ],
    ),
]


def count_seed_files(exp: Path, name: str) -> int:
    if not exp.is_dir():
        return -1
    return sum(1 for p in exp.glob("runs/**/seeds/*/" + name))


def validate_strand_a_ledger_sources(rows: list[dict], failures: list[str]) -> None:
    """Recompute all 80 Strand A ledger rows from their released source records."""

    exp1 = (
        ROOT
        / "experiments"
        / "strand-a-reward"
        / "exp-1-cross-space-optimizer-comparison"
    )
    strand_a = [row for row in rows if row.get("strand") == "A"]
    if len(strand_a) != 80:
        failures.append(
            f"thread_t_candidate_ledger.csv: {len(strand_a)} Strand A rows, expected 80"
        )
        return

    for row in strand_a:
        entry_id = row.get("entry_id", "<unknown>")
        try:
            source_dir = exp1 / row["source_record"]
            results = json.loads(
                (source_dir / "results.json").read_text(encoding="utf-8")
            )
            reeval_a = json.loads(
                (source_dir / "reevaluation.json").read_text(encoding="utf-8")
            )
            reeval_b = json.loads(
                (source_dir / "reevaluation_b.json").read_text(encoding="utf-8")
            )
            search = float(results["best_fitness"])
            fresh_a = float(reeval_a["reeval_fitness"])
            fresh_b = float(reeval_b["reeval_fitness"])
            fresh = (fresh_a + fresh_b) / 2
            gap = search - fresh
            expected = (
                float(row["search_estimate"]),
                float(row["fresh_estimate"]),
                float(row["gap"]),
            )
            actual = (search, fresh, gap)
            if not all(
                math.isclose(a, e, rel_tol=0, abs_tol=1e-9)
                for a, e in zip(actual, expected)
            ):
                raise ValueError(f"ledger {expected} != source {actual}")
            if source_dir.name != row["candidate_id"]:
                raise ValueError("candidate_id does not match source directory")
            for label, payload in (("a", reeval_a), ("b", reeval_b)):
                if not math.isclose(
                    float(payload["orig_fitness"]), search, rel_tol=0, abs_tol=1e-12
                ):
                    raise ValueError(f"offset {label} source fitness mismatch")
                if not math.isclose(
                    search - float(payload["reeval_fitness"]),
                    float(payload["gap"]),
                    rel_tol=0,
                    abs_tol=1e-12,
                ):
                    raise ValueError(f"offset {label} gap arithmetic mismatch")
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            failures.append(f"Thread T Strand A source {entry_id}: {exc}")


def validate_real_xgboost_sources(failures: list[str]) -> None:
    root = ROOT / "experiments" / "thread-t-reeval" / "data" / "real_xgboost"
    instances = ("31", "1067", "1464")
    methods = ("bayesian_opt", "cma_es", "ga", "random_search")
    expected_cells = {
        f"yahpo_rbv2_xgboost_real_{instance}_{method}"
        for instance in instances
        for method in methods
    }
    paths = sorted(root.glob("*/seed_*/reevaluation*.json"))
    if len(paths) != 240:
        failures.append(
            f"real-XGBoost inputs: {len(paths)} records, expected exactly 240"
        )
    if {path.parents[1].name for path in paths} != expected_cells:
        failures.append("real-XGBoost inputs: catalogue cell membership differs")
    for cell in expected_cells:
        cell_root = root / cell
        seeds = [path for path in cell_root.glob("seed_*") if path.is_dir()]
        if len(seeds) != 10:
            failures.append(
                f"real-XGBoost inputs: {cell} has {len(seeds)} seeds, expected 10"
            )
        for seed in seeds:
            if {path.name for path in seed.glob("reevaluation*.json")} != {
                "reevaluation.json",
                "reevaluation_b.json",
            }:
                failures.append(f"real-XGBoost inputs: incomplete offsets in {seed}")
    for path in paths:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not math.isclose(
                float(payload["orig_fitness"]) - float(payload["reeval_fitness"]),
                float(payload["gap"]),
                rel_tol=0,
                abs_tol=1e-12,
            ):
                raise ValueError("gap arithmetic mismatch")
            forbidden = {"hostname", "reevaluated_at", "wall_time_s"} & payload.keys()
            if forbidden:
                raise ValueError(f"non-anonymous metadata present: {sorted(forbidden)}")
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            failures.append(f"real-XGBoost input {path.relative_to(ROOT)}: {exc}")


def validate_json_payloads(failures: list[str]) -> None:
    """Ensure every tracked JSON payload is accepted by a standard parser."""

    if (ROOT / ".git").is_dir():
        try:
            result = subprocess.run(
                ["git", "ls-files", "-z", "*.json"],
                cwd=ROOT,
                check=True,
                capture_output=True,
            )
            paths = [ROOT / item for item in result.stdout.decode().split("\0") if item]
        except (OSError, subprocess.CalledProcessError, UnicodeDecodeError) as exc:
            failures.append(f"cannot enumerate tracked JSON files: {exc}")
            return
    else:
        paths = [
            path
            for path in ROOT.rglob("*.json")
            if not {".git", ".venv", "wandb", "__pycache__"} & set(path.parts)
        ]
    malformed = []
    for path in paths:
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            malformed.append(f"{path.relative_to(ROOT)} ({exc})")
    if malformed:
        failures.append(
            f"tracked JSON payloads: {len(malformed)} malformed; "
            + "; ".join(malformed[:8])
        )
    print(f"  Parsed {len(paths)} tracked JSON files with the standard library")


def validate_final_audit_ledgers(failures: list[str]) -> None:
    thread_path = ROOT / "analysis/figure-data/thread_t_candidate_ledger.csv"
    thread_sha256 = "e831873d2b699a6d538d6db6411cc4be899d38e410057d854ca31e7c0ac4650c"
    thread_columns = {
        "entry_id",
        "strand",
        "selection",
        "design_space",
        "candidate_id",
        "source_n",
        "fresh_n",
        "unit",
        "search_estimate",
        "fresh_estimate",
        "gap",
        "source_record",
    }
    expected_catalogue = Counter(
        {
            ("A", "BO-TPE", "reward_weights", "fitness", 1, 2): 10,
            ("A", "BO-TPE", "sensory_schedules", "fitness", 1, 2): 10,
            ("A", "CMA-ES", "reward_weights", "fitness", 1, 2): 10,
            ("A", "CMA-ES", "sensory_schedules", "fitness", 1, 2): 10,
            ("A", "GA", "reward_weights", "fitness", 1, 2): 10,
            ("A", "GA", "sensory_schedules", "fitness", 1, 2): 10,
            ("A", "Random Search", "reward_weights", "fitness", 1, 2): 10,
            ("A", "Random Search", "sensory_schedules", "fitness", 1, 2): 10,
            ("B.1", "BO-TPE", "prescribed_fovea", "success_pp", 3, 6): 5,
            ("B.2", "Grid", "learned_mask_beta", "success_pp", 5, 6): 3,
            ("B.4", "BO-TPE", "input_low_pass", "fitness", 3, 6): 5,
            ("B.4", "BO-TPE", "kernel_weight_support", "fitness", 3, 6): 5,
        }
    )
    try:
        if hashlib.sha256(thread_path.read_bytes()).hexdigest() != thread_sha256:
            failures.append(
                "thread_t_candidate_ledger.csv: bytes differ from the final audited ledger"
            )
        with thread_path.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)
            fields = set(reader.fieldnames or ())
        if not thread_columns <= fields:
            failures.append(
                "thread_t_candidate_ledger.csv: missing columns "
                f"{sorted(thread_columns - fields)}"
            )
        if len(rows) != 98:
            failures.append(
                f"thread_t_candidate_ledger.csv: {len(rows)} rows, expected exactly 98"
            )
        catalogue = Counter(
            (
                r["strand"],
                r["selection"],
                r["design_space"],
                r["unit"],
                int(r["source_n"]),
                int(r["fresh_n"]),
            )
            for r in rows
        )
        if catalogue != expected_catalogue:
            failures.append(
                "thread_t_candidate_ledger.csv: catalogue membership, units, or sample "
                "sizes differ from the final audited design"
            )
        if len({r["entry_id"] for r in rows}) != len(rows):
            failures.append(
                "thread_t_candidate_ledger.csv: entry_id values are not unique"
            )
        positive = 0
        for row in rows:
            search, fresh, gap = (
                float(row["search_estimate"]),
                float(row["fresh_estimate"]),
                float(row["gap"]),
            )
            if not all(math.isfinite(v) for v in (search, fresh, gap)):
                raise ValueError("non-finite estimate")
            if not math.isclose(search - fresh, gap, rel_tol=0, abs_tol=1e-6):
                raise ValueError(f"gap mismatch for {row['entry_id']}")
            if not row["candidate_id"] or not row["source_record"]:
                raise ValueError(f"missing provenance for {row['entry_id']}")
            positive += gap > 0
        if positive != 94:
            failures.append(
                f"thread_t_candidate_ledger.csv: {positive} positive gaps, expected 94"
            )
        validate_strand_a_ledger_sources(rows, failures)
    except (OSError, csv.Error, KeyError, TypeError, ValueError) as exc:
        failures.append(f"thread_t_candidate_ledger.csv: malformed ledger ({exc})")

    strand_a_path = ROOT / "analysis/figure-data/strand_a_fresh_run_vectors.csv"
    strand_a_sha256 = "52477cfb65bb99715d62f85cf16b8f61c57a9df8310b5904b2d4af1f455dd809"
    methods = {
        "ga",
        "random_search",
        "bayesian_opt",
        "cma_es",
        "extrinsic_only",
        "uniform",
        "hand_tuned",
    }
    expected_seeds = {42, 123, 456, 789, 1234, 1337, 2345, 3456, 4567, 5678}
    try:
        if hashlib.sha256(strand_a_path.read_bytes()).hexdigest() != strand_a_sha256:
            failures.append(
                "strand_a_fresh_run_vectors.csv: bytes differ from the final audited vectors"
            )
        with strand_a_path.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)
            fields = set(reader.fieldnames or ())
        if fields != {"seed"} | methods:
            failures.append(
                "strand_a_fresh_run_vectors.csv: columns do not match the seven-method design"
            )
        if len(rows) != 10:
            failures.append(
                f"strand_a_fresh_run_vectors.csv: {len(rows)} rows, expected exactly 10"
            )
        if {int(r["seed"]) for r in rows} != expected_seeds:
            failures.append(
                "strand_a_fresh_run_vectors.csv: seed membership does not match"
            )
        for row in rows:
            values = [float(row[m]) for m in methods]
            if not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
                raise ValueError(f"invalid fitness vector at seed {row['seed']}")
    except (OSError, csv.Error, KeyError, TypeError, ValueError) as exc:
        failures.append(f"strand_a_fresh_run_vectors.csv: malformed ledger ({exc})")


def main() -> int:
    failures: list[str] = []
    print("Per-seed evidence (files under runs/**/seeds/*/)\n")
    print(f"  {'study':52s} {'metadata':>10s} {'results':>10s}")
    for rel, label, exp_meta, exp_res in SEED_EVIDENCE:
        d = ROOT / rel
        if not d.is_dir():
            failures.append(f"missing directory: {rel} ({label})")
            print(f"  {label:52s} {'MISSING':>10s} {'MISSING':>10s}")
            continue
        m = count_seed_files(d, "metadata.json")
        r = count_seed_files(d, "results.json")
        bad = ""
        if m < exp_meta:
            failures.append(f"{label}: {m} metadata.json, expected at least {exp_meta}")
            bad = "  <== SHORT"
        if r < exp_res:
            failures.append(f"{label}: {r} results.json, expected at least {exp_res}")
            bad = "  <== SHORT"
        print(f"  {label:52s} {m:10d} {r:10d}{bad}")

    print("\nNamed artifacts cited by the thesis\n")
    for rel, why, min_files in NAMED_ARTIFACTS:
        p = ROOT / rel
        if min_files == 0:
            ok = p.is_file()
            status = "present" if ok else "MISSING OR NOT A REGULAR FILE"
            if not ok:
                failures.append(f"missing regular file: {rel} ({why})")
        elif p.is_dir():
            n = sum(1 for x in p.rglob("*") if x.is_file())
            ok = n >= min_files
            status = f"{n} files" if ok else f"{n} files  <== expected >= {min_files}"
            if not ok:
                failures.append(
                    f"{rel}: {n} files, expected at least {min_files} ({why})"
                )
        else:
            ok, status = False, "MISSING"
            failures.append(f"missing directory: {rel} ({why})")
        print(f"  [{'ok' if ok else 'XX'}] {rel}")
        print(f"       {why} -- {status}")

    plan34 = ROOT / "analysis/figure-data/plan34_winners_curse.csv"
    if plan34.is_file():
        plan34_sha256 = (
            "458b9e666a47d47bfbbd1b9c532a317465ecb5a49cb042dff4a970c56ae76a53"
        )
        expected_header = ["plan", "n", "mean", "ci_lo", "ci_hi"]
        expected = [
            ("plan3", 3, 9.0, -38.912313, 56.912313),
            ("plan3", 14, -0.64, -10.394079, 9.108364),
            ("plan4", 5, 8.4, -27.790353, 44.590353),
            ("plan4", 10, 3.7, -11.895411, 19.295411),
        ]
        try:
            if hashlib.sha256(plan34.read_bytes()).hexdigest() != plan34_sha256:
                failures.append(
                    "analysis/figure-data/plan34_winners_curse.csv: bytes differ from "
                    "the final audited input"
                )
            with plan34.open(newline="", encoding="utf-8") as fh:
                reader = csv.reader(fh)
                header = next(reader)
                raw_rows = list(reader)
            got = [
                (row[0], int(row[1]), float(row[2]), float(row[3]), float(row[4]))
                for row in raw_rows
                if len(row) == 5
            ]
        except (OSError, csv.Error, StopIteration, TypeError, ValueError) as exc:
            failures.append(
                f"analysis/figure-data/plan34_winners_curse.csv: malformed ({exc})"
            )
        else:
            if header != expected_header or len(raw_rows) != 4 or got != expected:
                failures.append(
                    "analysis/figure-data/plan34_winners_curse.csv: expected the exact "
                    "five-column header and four final audited rows in canonical order"
                )
            if len(raw_rows) != len({tuple(row) for row in raw_rows}):
                failures.append(
                    "analysis/figure-data/plan34_winners_curse.csv: duplicate rows"
                )
    else:
        failures.append(
            "analysis/figure-data/plan34_winners_curse.csv: missing or not a regular file"
        )

    validate_final_audit_ledgers(failures)
    validate_real_xgboost_sources(failures)

    print("\nRelease JSON integrity\n")
    validate_json_payloads(failures)

    print("\nCampaigns named by the thesis reproduction-package table\n")
    missing_campaigns = 0
    for pattern, label in CAMPAIGN_EVIDENCE:
        hits = [p for p in ROOT.glob(pattern) if p.is_dir()]
        if not hits:
            failures.append(f"missing campaign: {pattern} ({label})")
            missing_campaigns += 1
            print(f"  [XX] {label:52s} MISSING")
            print(f"       {pattern}")
    print(
        f"  {len(CAMPAIGN_EVIDENCE) - missing_campaigns} of {len(CAMPAIGN_EVIDENCE)}"
        f" named campaigns present"
    )

    print("\nRelease-wide record counts stated by the thesis\n")
    for label, expected, patterns in GLOB_EVIDENCE:
        n = sum(1 for pat in patterns for _ in ROOT.glob(pat))
        ok = n >= expected
        if not ok:
            failures.append(f"{label}: found {n}, thesis states at least {expected}")
        print(
            f"  [{'ok' if ok else 'XX'}] {label:42s} {n:5d}"
            f"{'' if ok else f'  <== expected >= {expected}'}"
        )

    print()
    if failures:
        print("THESIS-INPUT VERIFICATION FAILED:")
        for f in failures:
            print(f"  - {f}")
        print(
            "\nA failure means cited evidence is absent, short, malformed, or inconsistent"
        )
        print(
            "with the final audited records. Repair the release; do not lower the expectation."
        )
        return 1
    print(
        "THESIS INPUTS VERIFIED: cited artifacts are present at scale and final-audit "
        "ledgers pass integrity checks."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
