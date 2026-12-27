#!/usr/bin/env python3
"""Aggregate per-experiment compute totals (seeds, env-steps, compute-hours).

Walks every sub-project's ``runs/*/seeds/*/`` tree and sums the wall-clock
and environment-step fields recorded there. Schemas are heterogeneous across
experiments: per-experiment extractors normalise into a common record.

Outputs:
    analysis/compute-manifest/compute_manifest.csv  (audit trail; one row per run-dir)
    stdout: per-experiment auto totals + ``MANUAL_OVERRIDES`` chosen for the
    appendix + a paste-able LaTeX-row block.

Where on-disk data is partial (exp-5 has no per-seed dirs; exp-3 keeps
Phase 1-3 results outside ``seeds/``; exp-7 metadata has no timestamps), the
appendix figures come from retained ``PLAN.md`` and campaign ``run.md`` files.
``MANUAL_OVERRIDES`` records those release-relative sources inline so the
audit story is reproducible. exp-1 retains results-only
seed-shaped files without the metadata needed for compute accounting, but
needs no hand-sourced figure: ``extract_exp1`` walks its 254 outer-loop search
records under ``tmp/`` for all three columns.

Re-running on the same input is idempotent.
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

RELEASE_ROOT = Path(__file__).resolve().parents[2]

# The thesis-root original reads sibling development repositories by their
# repository names. This release co-locates those trees under experiments/,
# so the names are mapped rather than resolved directly. Keeping the original
# names as the keys is deliberate: they are what appendix table "Source and
# analysis pins" records as the provenance of each directory.
PROJECT_DIRS = {
    "exp-0-ga-optimized-reward-weights":
        "experiments/strand-a-reward/exp-0-ga-optimized-reward-weights",
    "exp-1-cross-space-optimizer-comparison":
        "experiments/strand-a-reward/exp-1-cross-space-optimizer-comparison",
    "exp-2-progressive-sensory-development": "experiments/strand-b3-sensory",
    "exp-3-foveated-vision": "experiments/strand-b1-prescribed",
    "exp-3-crafter-crossenv": "experiments/strand-b1-crossenv",
    "exp-4-emergent-foveation": "experiments/strand-b2-emergent",
    "exp-6-cortical-frequency-scaffolding": "experiments/strand-b4-cfs",
}


def project(name: str) -> Path:
    """Resolve a development-repository name to its directory in this release."""
    return RELEASE_ROOT / PROJECT_DIRS[name]
OUT_CSV = Path(__file__).resolve().parent / "compute_manifest.csv"


@dataclass
class RunRecord:
    experiment: str
    strand: str
    run_dir: str
    condition: str
    seeds: int = 0
    env_steps: int = 0
    wall_seconds: float = 0.0
    hardware: str = ""


@dataclass
class ExperimentTotals:
    experiment: str
    strand: str
    seeds: int = 0
    env_steps: int = 0
    gpu_hours: float = 0.0
    hardware: str = ""
    notes: str = ""
    runs: list[RunRecord] = field(default_factory=list)


@dataclass
class Override:
    """Replacement aggregate for the appendix row, plus the source line.

    A field left as ``None`` falls through to the walked value, so an override
    can patch a single column instead of the whole row, or supply nothing but
    the provenance note. exp-1 is the note-only case: every one of its columns
    is walked, and the override exists solely to record where the row's numbers
    come from and which earlier figure they supersede.
    """
    notes: str
    seeds: int | None = None
    env_steps: int | None = None
    gpu_hours: float | None = None
    hardware: str | None = None


def resolve_row(totals: ExperimentTotals, ovr: Override | None):
    """Merge an override over the walked totals. Returns the appendix row."""
    if ovr is None:
        return totals.seeds, totals.env_steps, totals.gpu_hours, totals.hardware, totals.notes, "auto"
    seeds = totals.seeds if ovr.seeds is None else ovr.seeds
    env_steps = totals.env_steps if ovr.env_steps is None else ovr.env_steps
    gpu_hours = totals.gpu_hours if ovr.gpu_hours is None else ovr.gpu_hours
    hardware = totals.hardware if ovr.hardware is None else ovr.hardware
    partial = any(f is None for f in (ovr.seeds, ovr.env_steps, ovr.gpu_hours))
    return seeds, env_steps, gpu_hours, hardware, ovr.notes, "PARTIAL" if partial else "MANUAL"


def _iso_to_seconds(start: str | None, end: str | None) -> float:
    if not start or not end:
        return 0.0
    try:
        s = datetime.fromisoformat(start)
        e = datetime.fromisoformat(end)
        return max(0.0, (e - s).total_seconds())
    except ValueError:
        return 0.0


def _load_json(path: Path) -> dict | None:
    try:
        with path.open() as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None


def _hostname_from(meta: dict | None) -> str:
    if not meta:
        return ""
    h = meta.get("hostname", "")
    if h and h != "unknown":
        return h
    return ""


def _walk_seeds(exp_dir: Path):
    runs_dir = exp_dir / "runs"
    if not runs_dir.is_dir():
        return
    for run_dir in sorted(runs_dir.iterdir()):
        seeds_dir = run_dir / "seeds"
        if not seeds_dir.is_dir():
            continue
        for seed_dir in sorted(seeds_dir.iterdir()):
            if not seed_dir.is_dir():
                continue
            meta = _load_json(seed_dir / "metadata.json")
            res = _load_json(seed_dir / "results.json")
            yield run_dir, seed_dir, meta, res


def extract_typical(exp_dir: Path, label: str, strand: str,
                    run_filter: Callable[[str], bool] | None = None) -> ExperimentTotals:
    """Default extractor for exp-2 / exp-3 / exp-4 / exp-7 trees.

    Wall-clock from ``elapsed_seconds`` if present, else from ISO timestamps
    in ``metadata.json``. Env-step count from ``total_steps`` (or
    ``total_frames`` for exp-7).

    ``run_filter`` selects a subset of run directories by name, so one tree can
    contribute more than one appendix row. exp-3 uses it to separate the
    original phase campaign from the later B.1 power campaign, which the
    appendix reports on its own line rather than folding into the earlier
    accounting.
    """
    totals = ExperimentTotals(experiment=label, strand=strand)
    per_run: dict[str, RunRecord] = {}
    hosts: set[str] = set()
    for run_dir, _seed_dir, meta, res in _walk_seeds(exp_dir):
        if run_filter is not None and not run_filter(run_dir.name):
            continue
        rec = per_run.setdefault(
            run_dir.name,
            RunRecord(experiment=label, strand=strand, run_dir=run_dir.name, condition=""),
        )
        rec.seeds += 1
        if res:
            rec.condition = rec.condition or res.get("condition", "") or res.get("mode", "")
            steps = res.get("total_steps")
            if steps is None and meta:
                steps = meta.get("total_frames")
            if isinstance(steps, (int, float)):
                rec.env_steps += int(steps)
            elapsed = res.get("elapsed_seconds")
            if isinstance(elapsed, (int, float)):
                rec.wall_seconds += float(elapsed)
            else:
                rec.wall_seconds += _iso_to_seconds(
                    (meta or {}).get("start_time"), (meta or {}).get("end_time")
                )
        host = _hostname_from(meta)
        if host:
            hosts.add(host)
            rec.hardware = host
    totals.runs = list(per_run.values())
    totals.seeds = sum(r.seeds for r in totals.runs)
    totals.env_steps = sum(r.env_steps for r in totals.runs)
    totals.gpu_hours = sum(r.wall_seconds for r in totals.runs) / 3600.0
    totals.hardware = ", ".join(sorted(hosts))
    return totals


def extract_exp6(exp_dir: Path, label: str, strand: str) -> ExperimentTotals:
    """exp-6: metadata.started_at + results.ended_at as Unix floats."""
    totals = ExperimentTotals(experiment=label, strand=strand)
    per_run: dict[str, RunRecord] = {}
    for run_dir, _seed_dir, meta, res in _walk_seeds(exp_dir):
        rec = per_run.setdefault(
            run_dir.name,
            RunRecord(experiment=label, strand=strand, run_dir=run_dir.name, condition=""),
        )
        rec.seeds += 1
        ended = (res or {}).get("ended_at")
        started = (meta or {}).get("started_at")
        if res:
            rec.condition = rec.condition or res.get("condition", "")
            steps = res.get("total_steps")
            if isinstance(steps, (int, float)):
                rec.env_steps += int(steps)
        if isinstance(started, (int, float)) and isinstance(ended, (int, float)):
            rec.wall_seconds += max(0.0, float(ended) - float(started))
        if (meta or {}).get("device") == "cuda":
            rec.hardware = "worker (cuda)"
    totals.runs = list(per_run.values())
    totals.seeds = sum(r.seeds for r in totals.runs)
    totals.env_steps = sum(r.env_steps for r in totals.runs)
    totals.gpu_hours = sum(r.wall_seconds for r in totals.runs) / 3600.0
    # exp-6 records the device but never a hostname, so the host comes from the
    # campaign dispatch records: every one of its six run.md files reports
    # "Worker | ivantha-worker-0", and the dispatch logs name worker-0 12,921
    # times and worker-1 not once. This read "worker-0/1 (cuda)" until
    # 2026-07-27, which overstated the hardware the experiment actually used.
    totals.hardware = "worker-0 (cuda)"
    return totals


def extract_exp0(exp_dir: Path, label: str, strand: str) -> ExperimentTotals:
    """exp-0: results.json has ``wall_time`` (seconds, GA outer loop)."""
    totals = ExperimentTotals(experiment=label, strand=strand)
    per_run: dict[str, RunRecord] = {}
    for run_dir, _seed_dir, _meta, res in _walk_seeds(exp_dir):
        rec = per_run.setdefault(
            run_dir.name,
            RunRecord(experiment=label, strand=strand, run_dir=run_dir.name, condition=""),
        )
        rec.seeds += 1
        if res:
            rec.condition = rec.condition or res.get("method", "")
            wt = res.get("wall_time")
            if isinstance(wt, (int, float)):
                rec.wall_seconds += float(wt)
    totals.runs = list(per_run.values())
    totals.seeds = sum(r.seeds for r in totals.runs)
    totals.gpu_hours = sum(r.wall_seconds for r in totals.runs) / 3600.0
    totals.hardware = "worker-0/1"
    totals.notes = "wall_time = GA outer-loop; per-eval env-steps not stored on disk"
    return totals


# Strand A's inner loop is one DDQN training run per chromosome scored. The
# thesis reports a full-scale fitness call as running closer to 25k realised
# env-steps than to its 90k cap, because Craftax episodes end on death well
# before the per-episode limit; the horizon-2x ladder rung doubles both the
# training and evaluation episode budgets, so its evaluations cost twice that.
EXP1_STEPS_PER_EVAL = 25_000
EXP1_H2X_MULTIPLIER = 2

# The seven methods that ran on Craftax. yahpo_*/bohb/hyperband_tpe records
# also live under tmp/ but are excluded from the thesis's Strand A analysis,
# so they are excluded here too (matching analyze_phase1.py's discovery rule).
EXP1_CRAFTAX_METHODS = frozenset({
    "ga", "random_search", "bayesian_opt", "cma_es",
    "extrinsic_only", "uniform", "hand_tuned",
})


def extract_exp1(exp_dir: Path, label: str, strand: str) -> ExperimentTotals:
    """exp-1: count the inner loop, which is where this experiment's cost lives.

    exp-1 writes no per-seed dirs, so ``_walk_seeds`` finds nothing. What it
    does write is one JSON per outer-loop search run under ``tmp/``, each
    recording the method and the ``n_evaluations`` that run actually spent.
    Summing those is the only reproducible route to this row.

    Counting evaluations rather than assuming the nominal budget matters: the
    three fixed baselines are single-point evaluations that ignore the budget
    entirely (``exp1/baselines/_fixed.py``), and the GA lands under budget
    because its population and generation counts rarely divide evenly into it.
    Applying the search budget to all seven methods overstates the inner layer
    by roughly half.

    Wall-clock comes from the same records. Each ``results.json`` carries a
    ``wall_time_s`` for the whole outer-loop run, so the row does not need the
    hand-sourced figure it used to carry. Every one of the matched records has
    the field, and the summed hours reconcile with the per-run medians (a
    96-evaluation Phase-1 search run at roughly 114 s per evaluation lands at
    the recorded 3.0 h), which is what makes the walked figure trustworthy.
    """
    totals = ExperimentTotals(experiment=label, strand=strand)
    per_run: dict[str, RunRecord] = {}
    raw_evals = 0
    missing_wall = 0
    for path in sorted(exp_dir.glob("tmp/**/*.json")):
        rec_json = _load_json(path)
        if not isinstance(rec_json, dict):
            continue
        method = rec_json.get("method")
        n_evals = rec_json.get("n_evaluations")
        if method not in EXP1_CRAFTAX_METHODS or not isinstance(n_evals, int):
            continue
        rung = path.relative_to(exp_dir / "tmp").parts[0]
        rec = per_run.setdefault(
            rung,
            RunRecord(experiment=label, strand=strand, run_dir=rung, condition="outer-loop search"),
        )
        rec.seeds += 1
        raw_evals += n_evals
        per_eval = EXP1_STEPS_PER_EVAL * (EXP1_H2X_MULTIPLIER if "horizon2x" in rung else 1)
        rec.env_steps += n_evals * per_eval
        wall = rec_json.get("wall_time_s")
        if isinstance(wall, (int, float)):
            rec.wall_seconds += float(wall)
        else:
            missing_wall += 1
        rec.hardware = "worker-0, worker-1"
    totals.runs = list(per_run.values())
    totals.seeds = sum(r.seeds for r in totals.runs)
    totals.env_steps = sum(r.env_steps for r in totals.runs)
    totals.gpu_hours = sum(r.wall_seconds for r in totals.runs) / 3600.0
    totals.hardware = "worker-0, worker-1"
    equivalents = totals.env_steps // EXP1_STEPS_PER_EVAL
    per_eval_s = (totals.gpu_hours * 3600.0 / raw_evals) if raw_evals else 0.0
    totals.notes = (f"{totals.seeds} outer-loop search runs launching {raw_evals} inner-loop "
                    f"DDQN training runs (summed n_evaluations); {equivalents} standard-horizon "
                    f"equivalents once the horizon-2x rung is counted at "
                    f"{EXP1_H2X_MULTIPLIER}x, at {EXP1_STEPS_PER_EVAL} realised env-steps each. "
                    f"Wall-clock walked from per-run wall_time_s ({missing_wall} records missing "
                    f"the field), giving {per_eval_s:.0f} s per inner evaluation.")
    return totals


def report_exp1_cost_model(exp_dir: Path) -> None:
    """Print the Strand A inner-loop cost model quoted by the body chapter.

    The evaluation chapter's cost table prices one inner evaluation and one
    search trajectory per rung. Those cells come from here rather than from
    hand arithmetic over the manifest row, because the pooled row mixes the
    25k-step rungs with the horizon-doubled one and a pooled per-evaluation
    figure would be an average over two different horizons.
    """
    rungs: dict[str, list[float]] = {}
    for path in sorted(exp_dir.glob("tmp/**/*.json")):
        rec = _load_json(path)
        if not isinstance(rec, dict):
            continue
        n_evals, wall = rec.get("n_evaluations"), rec.get("wall_time_s")
        if rec.get("method") not in EXP1_CRAFTAX_METHODS or not isinstance(n_evals, int):
            continue
        if not isinstance(wall, (int, float)) or n_evals < 1:
            continue
        # Fixed baselines spend one evaluation and ignore the budget, so they
        # price an evaluation but say nothing about a search trajectory.
        searcher = n_evals > 1
        rung = path.relative_to(exp_dir / "tmp").parts[0]
        rungs.setdefault(rung, []).extend(
            [float(n_evals), float(wall), 1.0 if searcher else 0.0])

    print("\n  Strand A inner-loop cost model (exp-1; body cost table):\n")
    print(f"  {'rung':22s} {'runs':>5s} {'evals':>7s} {'hours':>8s} "
          f"{'s/eval':>8s} {'searcher evals':>15s} {'h/trajectory':>13s}")
    for rung, flat in sorted(rungs.items()):
        triples = [flat[i:i + 3] for i in range(0, len(flat), 3)]
        evals = sum(t[0] for t in triples)
        hours = sum(t[1] for t in triples) / 3600.0
        searchers = [t for t in triples if t[2] == 1.0]
        if hours < 0.05:
            continue  # smoke rungs price nothing
        med_evals = statistics.median([t[0] for t in searchers]) if searchers else 0.0
        med_hours = statistics.median([t[1] / 3600.0 for t in searchers]) if searchers else 0.0
        print(f"  {rung:22s} {len(triples):5d} {evals:7,.0f} {hours:8.1f} "
              f"{hours * 3600 / evals:8.0f} {med_evals:15.0f} {med_hours:13.1f}")


def is_exp3_power_campaign(run_dir_name: str) -> bool:
    """The 2026-06/07 B.1 power campaign, which the appendix rows separately.

    The 2026-05-15 recheck enlargement shares the ``corl-seed-bump`` prefix but
    is already counted inside the phase campaign's 12-run recheck line, so it
    is excluded here to avoid double-counting.
    """
    return "corl-seed-bump" in run_dir_name and not run_dir_name.startswith("2026-05-15")


# Footnote c uses the individual budgets in strand-b1-prescribed/PLAN.md.
# The planned 20 reassessments cost ~10 h. Apply that rate to the emitted
# 5 x 3 x 2 commands and the May recheck, without carrying the plan's
# rounding of 446 to ~450 h into the revised estimate.
B1_PHASES = (
    # Run records, estimated mixed compute-hours
    (2, 1),      # smoke
    (30, 75),    # gaze comparison
    (144, 360),  # BO-TPE
    (30, 15),    # reassessment
    (12, 6),     # Trial 9 recheck
)


# Hand-curated aggregates that override the auto-extracted ones for the
# appendix table. Sourced from retained PLAN.md and campaign run.md files
# where on-disk metadata is partial (no per-seed dirs, no timestamps, or
# data lives outside ``seeds/``). Each entry's note records the source.
MANUAL_OVERRIDES: dict[str, Override] = {
    "exp-1 (cross-space optimiser comparison)": Override(
        notes=("Seeds, env-steps and wall-clock are all walked by extract_exp1 from the "
               "per-run records under exp-1/tmp/. Both phases ran the full seven-method "
               "design (four searchers plus three fixed baselines): Phase 1 over four "
               "budget rungs, Phase 2 at n=10 (run.md: '7 methods x 10 seeds = 70'). "
               "The row carried a hand-sourced 200 h from the exp-1 status notes until "
               "2026-07-27, when the per-run wall_time_s field was found to cover every "
               "one of the 254 matched records; the walked 488 h supersedes it."),
    ),
    "exp-3 (prescribed foveation)": Override(
        seeds=sum(runs for runs, _ in B1_PHASES),
        env_steps=11_400_000,
        gpu_hours=sum(hours for _, hours in B1_PHASES),
        hardware="worker-1",
        notes=("Phases 0-3 and the May Trial 9 recheck: "
               + " + ".join(str(runs) for runs, _ in B1_PHASES) + " runs, "
               + " + ".join(str(hours) for _, hours in B1_PHASES)
               + " estimated CPU/GPU compute-h. Use the individual budgets in "
               "experiments/strand-b1-prescribed/PLAN.md, with 0.5 h each for the "
               "30 commands in tmp/phase3/commands.txt and 12 rechecks. This estimate "
               "replaces the partial walk. Power and Crafter have separate rows."),
    ),
    "exp-5 (reward x sensory coevolution)": Override(
        seeds=350, env_steps=3_509 * 25_000 + 2 * 50, gpu_hours=150.0,
        hardware="worker-1",
        notes=("350 outer method/seed records comprise 70 Phase-1 tasks, 80 Phase-2 "
               "reevaluations, and 200 Phase-3 records. The Phase-1 search "
               "tasks contain 3,200 candidate evaluations, while its 30 fixed-baseline "
               "tasks contain one each; with Phases 2 and 3 this is 3,510 candidate "
               "trainings. The Top1 full-perception run labelled 42 had a cap of 2 x 50 "
               "training steps. The other 3,509 caps were 25k each. Sources: Strand C "
               "campaign notes and tmp/phase3-factorial results.json budgets."),
    ),
    "exp-5 (full-budget sensitivity)": Override(
        seeds=5, env_steps=15_350_000, gpu_hours=7.44,
        hardware="worker-1",
        notes=("Five completed outer runs: BO and GA each contain 150 candidate "
               "trainings, and three extrinsic-only runs contain one each. Four "
               "fresh-offset reevaluations add four trainings, for 307 x 50k = "
               "15.35M env-steps. Compute-hours sum retained wall_time_s fields. "
               "Source: the released exp-5/tmp/full-budget records and campaign "
               "run.md."),
    ),
    "exp-7 (foveated world model, post-thesis)": Override(
        seeds=32, env_steps=4_005_000, gpu_hours=33.0,
        hardware="worker-0, worker-1",
        notes=("Phase 0a (1 seed x 5k frames) + Phase 0b (1 seed x 1M frames) + "
               "Phase 1 (3 cond x 10 seeds x 100k frames). Wall-clock 15h48m at "
               "2-worker concurrency; per-seed metadata has no timestamps. "
               "Source: exp-7 run.md headers; out of scope for the thesis manifest."),
    ),
}


def main() -> int:
    manifest: list[ExperimentTotals] = [
        extract_exp0(project("exp-0-ga-optimized-reward-weights"),
                     "exp-0 (GA reward-weight pilot)", "Strand A"),
        extract_exp1(project("exp-1-cross-space-optimizer-comparison"),
                     "exp-1 (cross-space optimiser comparison)", "Strand A"),
        extract_typical(project("exp-2-progressive-sensory-development"),
                        "exp-2 (progressive sensory development)", "Strand B.3"),
        extract_typical(project("exp-3-foveated-vision"),
                        "exp-3 (prescribed foveation)", "Strand B.1",
                        run_filter=lambda n: not is_exp3_power_campaign(n)),
        extract_typical(project("exp-3-foveated-vision"),
                        "exp-3 (B.1 power campaign)", "Strand B.1",
                        run_filter=is_exp3_power_campaign),
        extract_typical(project("exp-3-crafter-crossenv"),
                        "exp-3-crafter (cross-environment transfer)", "Strand B.1"),
        extract_typical(project("exp-4-emergent-foveation"),
                        "exp-4 (emergent foveation)", "Strand B.2"),
        ExperimentTotals(experiment="exp-5 (reward x sensory coevolution)",
                         strand="Strand C"),
        ExperimentTotals(experiment="exp-5 (full-budget sensitivity)",
                         strand="Strand C"),
        extract_exp6(project("exp-6-cortical-frequency-scaffolding"),
                     "exp-6 (cortical-frequency scaffolding)", "Strand B.4"),
        # exp-7 (foveated world model) is omitted here. It is a post-thesis
        # follow-on, is not one of the thesis strands, and carries no row in
        # the appendix compute table this script feeds, so it is outside the
        # scope of this release.
    ]

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["experiment", "strand", "run_dir", "condition", "seeds",
                    "env_steps", "wall_seconds", "hardware"])
        for totals in manifest:
            for run in totals.runs:
                w.writerow([totals.experiment, totals.strand, run.run_dir,
                            run.condition, run.seeds, run.env_steps,
                            f"{run.wall_seconds:.1f}", run.hardware])
            if not totals.runs:
                w.writerow([totals.experiment, totals.strand, "(no per-seed dirs)",
                            "", 0, 0, "0.0", ""])

    def _fmt_steps(n: int) -> str:
        if n >= 1_000_000_000:
            return f"{n / 1e9:.2f}\\,B"
        if n >= 1_000_000:
            return f"{n / 1e6:.1f}\\,M"
        if n >= 1_000:
            return f"{n / 1e3:.0f}\\,k"
        return "---" if n == 0 else str(n)

    print(f"\n  wrote {OUT_CSV}\n")
    print("  per-experiment AUTO totals (from per-seed dirs):")
    print(f"  {'experiment':45s} {'strand':12s} {'seeds':>6s} "
          f"{'env-steps':>15s} {'compute-h':>10s}  hardware")
    for totals in manifest:
        print(f"  {totals.experiment:45s} {totals.strand:12s} "
              f"{totals.seeds:>6d} {totals.env_steps:>15d} "
              f"{totals.gpu_hours:>10.1f}  {totals.hardware}")
        if totals.notes:
            print(f"     auto-note: {totals.notes}")

    print("\n  appendix figures (auto, with MANUAL_OVERRIDES applied):\n")
    for totals in manifest:
        seeds, env_steps, gpu_hours, hw, note, tag = resolve_row(
            totals, MANUAL_OVERRIDES.get(totals.experiment))
        print(f"  [{tag}] {totals.experiment:45s} seeds={seeds:>5d}  "
              f"env-steps={env_steps:>12d}  compute-h={gpu_hours:>6.0f}  hw={hw}")
        if note:
            print(f"          source: {note}")

    print("\n  LaTeX rows (paste into appendix table):\n")
    tot_seeds = tot_steps = 0
    tot_hours = 0.0
    for totals in manifest:
        if totals.experiment.startswith("exp-7"):
            continue  # exp-7 lives in a footnote, not the master table
        seeds, env_steps, gpu_hours, hw, _note, _tag = resolve_row(
            totals, MANUAL_OVERRIDES.get(totals.experiment))
        env_cell = _fmt_steps(env_steps)
        if totals.experiment.startswith("exp-1"):
            env_cell = rf"$\approx {env_cell}$"
        gpu_cell = "---" if gpu_hours == 0 else f"{gpu_hours:.0f}"
        print(f"    {totals.experiment} & {totals.strand} & "
              f"{seeds} & {env_cell} & {gpu_cell} & {hw} \\\\")
        tot_seeds += seeds
        tot_steps += env_steps
        # The table displays whole compute-hours per row. Sum those displayed
        # cells so the printed total reconciles exactly with the visible
        # column rather than independently rounding the hidden-precision sum.
        tot_hours += round(gpu_hours)
    report_exp1_cost_model(project("exp-1-cross-space-optimizer-comparison"))

    # Printed so the appendix Total row is copied rather than re-added by hand;
    # check-compute-accounting.py enforces that it still sums after any edit.
    # LaTeX groups thousands as {,} so the comma is not typeset as punctuation.
    hours_cell = f"{tot_hours:,.0f}".replace(",", "{,}")
    print(f"    \\textbf{{Known Total}} & & --- & "
          f"\\textbf{{$\\approx {tot_steps / 1e6:.0f}$\\,M}} & "
          f"\\textbf{{$\\approx {hours_cell}$}} & \\\\")

    return 0


if __name__ == "__main__":
    sys.exit(main())
