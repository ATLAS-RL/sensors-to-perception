#!/usr/bin/env python3
"""Build the checked-in data for the Strand B.3 transient-effect figure.

The input is the public ``sensors-to-perception`` release. For each confirmation
horizon, the script pairs ``blur_@2500_clean`` and ``full_perception`` by seed
label, computes the success-rate difference at every scheduled checkpoint, and
writes the across-seed mean with a deterministic percentile bootstrap interval.

No training is performed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
from pathlib import Path

RELEASE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RELEASE_ROOT = RELEASE_ROOT
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent
CAMPAIGNS = {
    25: "2026-03-05_19-15_clean-transition-step9",
    50: "2026-03-05_19-15_clean-transition-step10",
    100: "2026-03-05_14-30_clean-transition-step8",
}
BASELINE = "full_perception"
TREATMENT = "blur_@2500_clean"
EXPECTED_PAIRS = 30
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20_260_729


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--release-root",
        type=Path,
        default=DEFAULT_RELEASE_ROOT,
        help="Path to the sensors-to-perception checkout.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Destination for the three CSVs and metadata JSON.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify that checked-in outputs are current without rewriting them.",
    )
    return parser.parse_args()


def load_condition(
    seed_root: Path, condition: str
) -> tuple[dict[int, dict[int, float]], list[Path]]:
    trajectories: dict[int, dict[int, float]] = {}
    inputs: list[Path] = []
    pattern = f"{condition}_seed_*/results.json"
    for result_path in sorted(seed_root.glob(pattern)):
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        seed = int(payload["seed"])
        if seed in trajectories:
            raise ValueError(f"duplicate seed {seed} for {condition} in {seed_root}")
        checkpoints = {
            int(row["timestep"]): 100.0 * float(row["success_rate"])
            for row in payload["checkpoint_evals"]
        }
        trajectories[seed] = checkpoints
        inputs.append(result_path)
    return trajectories, inputs


def bootstrap_mean_ci(values: list[float], *, seed: int) -> tuple[float, float, float]:
    if len(values) < 2:
        raise ValueError("at least two paired values are required")
    rng = random.Random(seed)
    n = len(values)
    means = [
        statistics.fmean(values[rng.randrange(n)] for _ in range(n))
        for _ in range(BOOTSTRAP_RESAMPLES)
    ]
    means.sort()
    lower = means[int(0.025 * BOOTSTRAP_RESAMPLES)]
    upper = means[int(0.975 * BOOTSTRAP_RESAMPLES)]
    return statistics.fmean(values), lower, upper


def source_digest(paths: list[Path], *, release_root: Path) -> str:
    """Hash release-relative identities and bytes so clones agree."""

    digest = hashlib.sha256()
    for path in sorted(paths):
        relative_path = path.relative_to(release_root)
        digest.update(relative_path.as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def build_horizon(release_root: Path, horizon_k: int) -> tuple[str, dict]:
    campaign = CAMPAIGNS[horizon_k]
    seed_root = (
        release_root / "experiments" / "strand-b3-sensory" / "runs" / campaign / "seeds"
    )
    baseline, baseline_inputs = load_condition(seed_root, BASELINE)
    treatment, treatment_inputs = load_condition(seed_root, TREATMENT)
    paired_seeds = sorted(set(baseline) & set(treatment))
    if len(paired_seeds) != EXPECTED_PAIRS:
        raise ValueError(
            f"{campaign}: expected {EXPECTED_PAIRS} paired seeds, found {len(paired_seeds)}"
        )
    if set(baseline) != set(treatment):
        raise ValueError(
            f"{campaign}: the two conditions do not have identical seed labels"
        )

    step_sets = {tuple(sorted(baseline[seed])) for seed in paired_seeds} | {
        tuple(sorted(treatment[seed])) for seed in paired_seeds
    }
    if len(step_sets) != 1:
        raise ValueError(f"{campaign}: checkpoint schedules differ across paired runs")
    steps = list(next(iter(step_sets)))

    lines = ["step_k,mean_delta_pp,ci_low_pp,ci_high_pp,n"]
    for step in steps:
        deltas = [treatment[seed][step] - baseline[seed][step] for seed in paired_seeds]
        mean, lower, upper = bootstrap_mean_ci(
            deltas,
            seed=BOOTSTRAP_SEED + horizon_k * 100_000 + step,
        )
        lines.append(
            f"{step / 1000:g},{mean:.6f},{lower:.6f},{upper:.6f},{len(deltas)}"
        )

    inputs = baseline_inputs + treatment_inputs
    metadata = {
        "campaign": campaign,
        "horizon_k": horizon_k,
        "baseline": BASELINE,
        "treatment": TREATMENT,
        "difference": "treatment minus baseline success rate, percentage points",
        "paired_seed_count": len(paired_seeds),
        "paired_seeds": paired_seeds,
        "checkpoint_steps": steps,
        "interval": {
            "method": "paired-seed percentile bootstrap of the mean difference",
            "confidence": 0.95,
            "resamples": BOOTSTRAP_RESAMPLES,
            "base_seed": BOOTSTRAP_SEED,
            "per_checkpoint_seed": "base_seed + horizon_k * 100000 + checkpoint_step",
        },
        "input_file_count": len(inputs),
        "input_sha256": source_digest(inputs, release_root=release_root),
    }
    return "\n".join(lines) + "\n", metadata


def write_or_check(path: Path, content: str, *, check: bool) -> None:
    if check:
        if not path.exists() or path.read_text(encoding="utf-8") != content:
            raise SystemExit(f"stale or missing generated file: {path}")
        return
    path.write_text(content, encoding="utf-8")


def main() -> None:
    args = parse_args()
    release_root = args.release_root.resolve()
    output_dir = args.output_dir.resolve()
    if not release_root.is_dir():
        raise SystemExit(f"release checkout not found: {release_root}")
    output_dir.mkdir(parents=True, exist_ok=True)

    all_metadata = {
        "schema_version": 2,
        "source": "sensors-to-perception/experiments/strand-b3-sensory/runs",
        "horizons": [],
    }
    for horizon_k in CAMPAIGNS:
        csv_content, metadata = build_horizon(release_root, horizon_k)
        csv_path = output_dir / f"evaluation-b3-transient-trajectory-{horizon_k}k.csv"
        write_or_check(csv_path, csv_content, check=args.check)
        all_metadata["horizons"].append(metadata)
        print(f"{'checked' if args.check else 'wrote'} {csv_path}")

    metadata_content = json.dumps(all_metadata, indent=2, sort_keys=True) + "\n"
    metadata_path = output_dir / "evaluation-b3-transient-trajectory-meta.json"
    write_or_check(metadata_path, metadata_content, check=args.check)
    print(f"{'checked' if args.check else 'wrote'} {metadata_path}")


if __name__ == "__main__":
    main()
