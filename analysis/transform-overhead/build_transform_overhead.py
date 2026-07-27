#!/usr/bin/env python3
"""Measure the per-step wall-clock cost of each perception transform.

The compute manifest answers "how much compute did the programme consume".
This script answers the narrower question a reader asks next: of that total,
how much is attributable to the perception transforms themselves rather than
to training an agent many times over? The thesis asserted the transforms were
cheap long before anything measured them; this is the measurement.

Method. Throughput is env-steps divided by the seed's own elapsed wall-clock,
taken from the same per-seed records the manifest walks. Two confounds make a
naive cross-campaign comparison worthless, so both are controlled by
construction:

1.  *Worker identity.* worker-1 runs under a clock and power lockdown, so its
    GPU pegs well below worker-0's boost. Rows are therefore grouped by
    hostname and never pooled across workers. Where a campaign wrote no
    hostname into its seed records, the wave declares one from its dispatch
    record rather than falling back to pooling.
2.  *Queue contention.* Wall-clock includes time lost to co-tenant jobs on the
    same worker, so a condition that happened to run against a busier queue
    looks slower for no reason of its own. Every comparison here is drawn from
    a single campaign wave, where the conditions were interleaved under the
    same queue state, and each row reports the peak concurrency observed so a
    reader can see when that state was not in fact comparable.

What survives those controls is reported as a ratio against a reference
condition named per wave, never as an absolute steps-per-second claim.

Outputs:
    analysis/transform-overhead/transform_overhead.csv  (audit trail; one row per group)
    stdout: per-wave tables and a paste-able LaTeX row block.

Re-running on the same input is idempotent.
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

RELEASE_ROOT = Path(__file__).resolve().parents[2]

# The thesis-root original reads sibling development repositories by their
# repository names. This release co-locates those trees under experiments/,
# so the names are mapped rather than resolved directly. Keeping the original
# names as the keys is deliberate: they are what appendix table "Source and
# analysis pins" records as the provenance of each directory. The helper is
# named project_dir rather than project because this module already binds
# `project` as a local in read_wave_seeds.
PROJECT_DIRS = {
    "exp-2-progressive-sensory-development": "experiments/strand-b3-sensory",
    "exp-3-foveated-vision": "experiments/strand-b1-prescribed",
    "exp-4-emergent-foveation": "experiments/strand-b2-emergent",
    "exp-6-cortical-frequency-scaffolding": "experiments/strand-b4-cfs",
}


def project_dir(name: str) -> Path:
    """Resolve a development-repository name to its directory in this release."""
    return RELEASE_ROOT / PROJECT_DIRS[name]


OUT_CSV = Path(__file__).resolve().parent / "transform_overhead.csv"


@dataclass(frozen=True)
class Wave:
    """One campaign wave whose conditions are mutually comparable.

    ``reference`` is the condition every other row in the wave is divided by.
    It is not always an unmodified-pixel arm: exp-3's late waves have no
    unfoveated condition at all, so their reference is prescribed foveation and
    their ratios read as "relative to prescribed", which the label records.

    ``declared_host`` supplies the hostname for campaigns whose per-seed records
    never wrote one. Grouping is always by host, so a wave with no recorded
    hostname and no declaration would silently pool whatever hosts it used, and
    a lockdown-throttled worker would end up compared against a boosting one.
    Declaring it from the campaign's own dispatch record keeps that impossible.
    """
    key: str
    project: str
    run_dir: str
    reference: str
    label: str
    declared_host: str = ""


WAVES: tuple[Wave, ...] = (
    # exp-6 wrote no hostname into any seed record, so the host is declared from
    # the campaign's own dispatch record: runs/*/run.md gives "Worker |
    # ivantha-worker-0" and its dispatch.log names ivantha-worker-0 12,921 times
    # and worker-1 not once, across every exp-6 campaign.
    Wave(
        key="b4-phase1",
        project="exp-6-cortical-frequency-scaffolding",
        run_dir="2026-04-18_15-40_001-phase1-main",
        reference="pixel_baseline",
        label="B.4 frequency scaffolding, Phase 1",
        declared_host="worker-0",
    ),
    Wave(
        key="b2-phase1",
        project="exp-4-emergent-foveation",
        run_dir="2026-04-17_17-25_003-phase1-mask-comparison",
        reference="pixel_baseline",
        label="B.2 mask comparison, Phase 1",
    ),
    # exp-3's tile-grid ablation isolates the gaze grid at fixed geometry: both
    # arms apply the same transform and differ only in how many candidate
    # fixation tiles the grid offers.
    Wave(
        key="b1-grid",
        project="exp-3-foveated-vision",
        run_dir="2026-05-21_18-08_corl-tile-grid-ablation",
        reference="trial9_grid7",
        label="B.1 gaze-grid ablation",
    ),
)

# The July B.1 power wave ran prescribed and learned-gaze arms back to back at
# one job per worker, which makes it the only uncontended comparison in the
# programme. It spans several run directories per arm, so it is assembled from
# a condition-to-run-dir map rather than a single wave.
B1_PRESCRIBED_VS_LEARNED = {
    "project": "exp-3-foveated-vision",
    "label": "B.1 prescribed vs learned gaze (uncontended)",
    "reference": "trial9_seedbump",
    "run_dirs": (
        "2026-07-12_21-07_corl-seed-bump-trial9",
        "2026-07-13_00-00_corl-seed-bump-trial9",
        "2026-07-13_01-28_corl-seed-bump-trial9",
        "2026-07-12_21-03_corl-seed-bump-learned",
        "2026-07-13_01-26_corl-seed-bump-learned",
        "2026-07-13_01-31_corl-seed-bump-learned",
    ),
}

# Strand B.3's heavy conditions carry a second encoder, and they are the only
# arms in the programme whose cost is a different order of magnitude rather than
# a percentage. They are reported as scale notes rather than transform rows,
# because a dual encoder is a change of architecture and not a transform on the
# input.
#
# Two waves, and only one of them is interpretable. The plan5 wave ran every
# condition on CPU deliberately, for parity around the progwd dual-encoder's
# CUDA deadlock, so its ratio holds the device fixed and isolates the encoder.
# The earlier auxiliary-prediction wave mixed a GPU baseline against CPU-pinned
# treatment arms, so its much larger ratio confounds the device with the
# architecture and no clean attribution can be recovered from the records.
CONTEXT_WAVES: tuple[tuple[str, Wave], ...] = (
    ("device-controlled", Wave(
        key="b3-plan5",
        project="exp-2-progressive-sensory-development",
        run_dir="2026-04-16_04-52_plan5-a1-progwd-100k",
        reference="pixel_baseline",
        label="B.3 dual encoder, device held fixed (all CPU)",
    )),
    ("device-confounded", Wave(
        key="b3-aux",
        project="exp-2-progressive-sensory-development",
        run_dir="2026-04-14_00-50_plan3-a1-aux-prediction",
        reference="pixel_baseline",
        label="B.3 auxiliary prediction, mixed device (not interpretable)",
    )),
)


# On-disk condition identifiers carry no meaning to a reader, so the appendix
# table names each condition in prose. The mapping lives here rather than in the
# LaTeX so that every cell of that table, its label included, comes out of this
# script: the one cell that was previously transcribed by hand, the worker
# column, is what carried a wrong host into the appendix on 2026-07-27.
PROSE_LABELS: dict[str, str] = {
    "pixel_baseline": "Unmodified pixels",
    "cfs_net": "Kernel mask, network side",
    "blur_baseline": "Fixed input blur",
    "cfs_input": "Band-pass, input side",
    "cfs_coupled": "Band-pass and kernel mask together",
    "cbs_baseline": "Feature-map smoothing",
    "uniform_mask": "Uniform mask",
    "onehot_center": "Fixed centre mask",
    "learned_b1e-5": r"Learned soft mask ($\beta = 10^{-5}$)",
    "learned_b1e-3": r"Learned soft mask ($\beta = 10^{-3}$)",
    "trial9_grid7": r"Prescribed foveation, $49$-tile grid",
    "trial9_grid21": r"Prescribed foveation, $441$-tile grid",
    "trial9_seedbump": "Prescribed foveation",
    "learned_seedbump": "Learned gaze",
}


@dataclass
class Seed:
    condition: str
    host: str
    start: datetime
    end: datetime
    steps: int

    @property
    def sps(self) -> float:
        return self.steps / (self.end - self.start).total_seconds()


def _load(path: Path) -> dict:
    try:
        with path.open() as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def read_seed(seed_dir: Path) -> Seed | None:
    """Normalise the two on-disk timestamp schemas into one record.

    exp-2/3/4 write ISO ``start_time``/``end_time`` into ``metadata.json``.
    exp-6 writes a Unix ``started_at`` into the metadata and the matching
    ``ended_at`` into the results, so the pair has to be read across both files.
    """
    meta, res = _load(seed_dir / "metadata.json"), _load(seed_dir / "results.json")
    if not meta:
        return None

    start = end = None
    if meta.get("start_time") and meta.get("end_time"):
        try:
            start = datetime.fromisoformat(meta["start_time"])
            end = datetime.fromisoformat(meta["end_time"])
        except ValueError:
            return None
    elif isinstance(meta.get("started_at"), (int, float)) and isinstance(
            res.get("ended_at"), (int, float)):
        start = datetime.fromtimestamp(float(meta["started_at"]))
        end = datetime.fromtimestamp(float(res["ended_at"]))
    if start is None or end is None or end <= start:
        return None

    steps = res.get("total_steps")
    if not isinstance(steps, (int, float)) or steps <= 0:
        return None

    return Seed(
        condition=meta.get("condition") or res.get("condition") or "?",
        host=(meta.get("hostname") or "").replace("ivantha-", ""),
        start=start,
        end=end,
        steps=int(steps),
    )


def collect(project: str, run_dirs: tuple[str, ...] | list[str],
            declared_host: str = "") -> list[Seed]:
    """Read every seed of the named run directories.

    ``declared_host`` fills the hostname for campaigns that never recorded one.
    A seed left with no host at all is dropped rather than pooled, because a
    ratio taken across two workers of different clocks is not a measurement of
    the transform.
    """
    out: list[Seed] = []
    for run_dir in run_dirs:
        base = project_dir(project) / "runs" / run_dir / "seeds"
        if not base.is_dir():
            print(f"  WARNING: {project}/runs/{run_dir}/seeds not found", file=sys.stderr)
            continue
        for seed_dir in sorted(base.iterdir()):
            if seed_dir.is_dir() and (seed := read_seed(seed_dir)) is not None:
                seed.host = seed.host or declared_host
                if not seed.host:
                    print(f"  WARNING: no host for {project}/{run_dir}/{seed_dir.name}; "
                          "declare one on the Wave", file=sys.stderr)
                    continue
                out.append(seed)
    return out


def peak_concurrency(seeds: list[Seed]) -> int:
    """Maximum number of these runs alive at once, as a contention proxy."""
    events = sorted([(s.start, 1) for s in seeds] + [(s.end, -1) for s in seeds])
    live = peak = 0
    for _, delta in events:
        live += delta
        peak = max(peak, live)
    return peak


@dataclass
class Group:
    wave: str
    condition: str
    host: str
    n: int
    median_sps: float
    q1: float
    q3: float
    peak: int
    ratio: float = 0.0

    @property
    def spread_pct(self) -> float:
        """Interquartile spread as a percentage of the median.

        This is the honest error bar on every ratio in the table. Where it is a
        percentage point or two the ratio is solid; where it runs to tens of
        percent the wave was contended and the ratio is a range, not a point.
        """
        return 100.0 * (self.q3 - self.q1) / self.median_sps if self.median_sps else 0.0


def group_seeds(seeds: list[Seed], wave: str, reference: str) -> list[Group]:
    buckets: dict[tuple[str, str], list[Seed]] = {}
    for s in seeds:
        buckets.setdefault((s.condition, s.host), []).append(s)

    groups: list[Group] = []
    for (condition, host), members in buckets.items():
        rates = sorted(m.sps for m in members)
        q1, q3 = (statistics.quantiles(rates, n=4)[0],
                  statistics.quantiles(rates, n=4)[2]) if len(rates) >= 4 else (rates[0], rates[-1])
        groups.append(Group(wave=wave, condition=condition, host=host, n=len(rates),
                            median_sps=statistics.median(rates), q1=q1, q3=q3,
                            peak=peak_concurrency(members)))

    # Ratios are taken within a host so a lockdown-throttled worker is never
    # compared against a boosting one.
    refs = {g.host: g.median_sps for g in groups if g.condition == reference}
    for g in groups:
        base = refs.get(g.host)
        g.ratio = base / g.median_sps if base and g.median_sps else 0.0
    return sorted(groups, key=lambda g: (g.host, -g.median_sps))


def main() -> int:
    all_groups: list[Group] = []

    for wave in WAVES:
        seeds = collect(wave.project, (wave.run_dir,), wave.declared_host)
        if seeds:
            all_groups += group_seeds(seeds, wave.label, wave.reference)

    b1 = B1_PRESCRIBED_VS_LEARNED
    seeds = collect(str(b1["project"]), tuple(b1["run_dirs"]))
    if seeds:
        all_groups += group_seeds(seeds, str(b1["label"]), str(b1["reference"]))

    context_groups: list[Group] = []
    context_kind: dict[str, str] = {}
    for kind, wave in CONTEXT_WAVES:
        seeds = collect(wave.project, (wave.run_dir,), wave.declared_host)
        if seeds:
            context_groups += group_seeds(seeds, wave.label, wave.reference)
            context_kind[wave.label] = kind

    with OUT_CSV.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["wave", "condition", "worker", "n", "median_steps_per_s",
                    "q1", "q3", "iqr_pct_of_median", "peak_concurrency", "ratio_to_reference"])
        for g in all_groups + context_groups:
            w.writerow([g.wave, g.condition, g.host, g.n, f"{g.median_sps:.1f}",
                        f"{g.q1:.1f}", f"{g.q3:.1f}", f"{g.spread_pct:.1f}",
                        g.peak, f"{g.ratio:.2f}"])
    print(f"\n  wrote {OUT_CSV}\n")

    header = (f"  {'condition':26s} {'worker':10s} {'n':>4s} {'steps/s':>9s} "
              f"{'IQR%':>6s} {'peak':>5s} {'ratio':>6s}")
    for wave in dict.fromkeys(g.wave for g in all_groups + context_groups):
        print(f"  {wave}")
        print(header)
        for g in (x for x in all_groups + context_groups if x.wave == wave):
            print(f"  {g.condition:26s} {g.host:10s} {g.n:4d} {g.median_sps:9.1f} "
                  f"{g.spread_pct:6.1f} {g.peak:5d} {g.ratio:6.2f}")
        print()

    print("  LaTeX rows (paste into the appendix overhead table):\n")
    first = True
    for wave in dict.fromkeys(g.wave for g in all_groups):
        if not first:
            print(r"    \midrule")
        first = False
        for g in (x for x in all_groups if x.wave == wave):
            ratio = "reference" if abs(g.ratio - 1.0) < 1e-9 else f"${g.ratio:.2f}\\times$"
            label = PROSE_LABELS.get(g.condition, g.condition)
            print(f"    {label} & {g.host} & {g.n} & {g.median_sps:.0f} & "
                  f"{ratio} & {g.spread_pct:.0f}\\% \\\\")

    print("  scale notes (reported as prose, not as transform rows):\n")
    for label, kind in context_kind.items():
        ratios = [g.ratio for g in context_groups if g.wave == label and g.ratio > 1.5]
        if not ratios:
            continue
        span = (f"{min(ratios):.0f}x" if max(ratios) - min(ratios) < 1
                else f"{min(ratios):.0f}x to {max(ratios):.0f}x")
        verdict = ("quotable: device held fixed" if kind == "device-controlled"
                   else "NOT quotable: device confounded with architecture")
        print(f"    {label}\n      treated arms ran {span} slower than the wave's "
              f"pixel baseline  [{verdict}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
