"""Audit the frozen Craftax Trial 9 pools. See README for inputs and scope."""

import argparse
import csv
import json
import shlex
from pathlib import Path
from statistics import mean, variance

from scipy.stats import mannwhitneyu

BASE = (42, 123, 456)
PHASE1 = (*BASE, 789, 1337, 2024, 3141, 4242, 5678, 9999)
MANIFEST = Path(__file__).resolve().parents[1] / "trial9_cohorts.csv"


def require(ok, context):
    if not ok:
        raise ValueError(f"Inconsistent Trial 9 evidence: {context}")


def extract(root):
    """Use saved run arguments and resolved agent settings, never today's defaults."""
    import yaml

    rows = []
    for pattern, arm, phase in [
        ("tmp/phase2/trial_009/seed_*", "search", "phase2"),
        ("tmp/phase3/top04_offset*/seed_*", "prescribed_t9", "phase3"),
        ("tmp/phase1/learned/seed_*", "learned_gaze", "phase1"),
        ("tmp/phase1/fixed_center/seed_*", "fixed_centre", "phase1"),
        ("runs/*_corl-seed-bump-trial9/seeds/*", "prescribed_t9", "extension"),
        ("runs/*_corl-seed-bump-learned/seeds/*", "learned_gaze", "extension"),
        ("runs/*_corl-seed-bump-fixedcentre/seeds/*", "fixed_centre", "extension"),
    ]:
        for path in sorted(root.glob(pattern)):
            result = json.loads((path / "results.json").read_text())
            (config,) = path.glob("wandb/run-*/files/config.yaml")
            saved = yaml.safe_load(config.read_text())
            (run,) = saved["_wandb"]["value"]["e"].values()
            weight = saved["agent"]["value"]["gaze"]["gaze_loss_weight"]
            rel = path.relative_to(root)
            require(Path(run["root"]).parts[-len(rel.parts) :] == rel.parts, rel)
            seed = result["seed"]
            condition = result["condition"]
            policy = result["gaze_policy"]
            require(policy == ("fixed_center" if arm == "fixed_centre" else "learned"), rel)
            hp = result["fovea_hp"]
            geometry = (hp["fovea_radius"], hp["base_blur"], hp["peripheral_blur"])
            if arm in ("search", "prescribed_t9"):
                require(tuple(round(x, 4) for x in geometry) == (13.5773, 0.4424, 4.5027), rel)
            else:
                require(geometry == (8, 0.5, 4), rel)
            args = run["args"]
            command = shlex.join([run["codePath"], *args])
            if phase == "extension":
                name = path.parents[1].name.split("-bump-")[-1]
                require(
                    condition == f"{name}_seedbump" and path.name == f"{condition}_seed_{seed}", rel
                )
                require(run["codePath"] == f"scripts/run_seedbump_{name}.py", rel)
                index = int(args[0].split("=")[1])
                require(args == [f"+bump_index={index}"], rel)
                first = {"trial9": 3, "learned": 50, "fixedcentre": 20}[name]
                require(seed == (first + index // 3) * 10000 + BASE[index % 3], rel)
                role = "fresh" if arm == "prescribed_t9" else "control"
                phase_name = str(rel.parts[1])
            else:
                source = path.parent if phase == "phase2" else path.parents[1]
                commands = (source / "commands.txt").read_text().splitlines()
                require(commands.count("uv run python " + command) == 1, rel)
                flags = dict(zip(args[::2], args[1::2]))
                require(flags["--phase"] == result["phase"] == phase, rel)
                require(flags["--condition"] == condition == path.parent.name, rel)
                require(int(flags["--seed"]) == seed and path.name == f"seed_{seed:04d}", rel)
                require(flags["--gaze-policy"] == policy, rel)
                if phase != "phase1":
                    require(float(flags["--gaze-loss-weight"]) == weight, rel)
                role = {"phase1": "control", "phase2": "search", "phase3": "selection"}[phase]
                phase_name = phase
            scores = result["eval_successes"]
            require(len(scores) == 50 and mean(scores) == result["eval_success_rate"], rel)
            rows.append(
                dict(
                    arm=arm,
                    phase=phase_name,
                    role=role,
                    seed=seed,
                    gaze_policy=policy,
                    gaze_loss_weight="0.001410" if weight == 0.001410 else str(weight),
                    eval_success_rate=mean(scores),
                    result=str(rel / "results.json"),
                    config=str(rel / "wandb/run-*/files/config.yaml"),
                    command=command,
                )
            )
    return rows


def audit(rows, supplement=None):
    def pool(arm, role, seeds):
        subset = [r for r in rows if r["arm"] == arm and r["role"] == role]
        subset.sort(key=lambda r: int(r["seed"]))
        require([int(r["seed"]) for r in subset] == list(seeds), (arm, role))
        weight = 0.001410 if role in ("search", "selection") else 0.001
        require(all(float(r["gaze_loss_weight"]) == weight for r in subset), (arm, role, weight))
        return subset

    def grid(first, count):
        return [(first + i // 3) * 10000 + BASE[i % 3] for i in range(count)]

    def rates(group):
        return [float(r["eval_success_rate"]) for r in group]

    require(len(rows) == len({r["result"] for r in rows}) == 285, "result inventory")
    search = rates(pool("search", "search", BASE))
    selected = rates(pool("prescribed_t9", "selection", grid(1, 6)))
    extensions = pool("prescribed_t9", "fresh", grid(3, 120))
    for r, month in zip(extensions, ["05"] * 12 + ["06"] * 18 + ["07"] * 90):
        require(r["phase"].startswith("2026-" + month), r["result"])
    fresh = rates(extensions)
    fixed = rates(pool("fixed_centre", "control", [*PHASE1, *grid(20, 26)]))
    learned = rates(pool("learned_gaze", "control", [*PHASE1, *grid(50, 110)]))
    if supplement:
        with supplement.open() as f:
            ledger = list(csv.DictReader(f))
        # The historical export sorted within extension campaign and across each control.
        ordered = sorted(extensions, key=lambda r: (r["phase"], float(r["eval_success_rate"])))
        for arm, expected in [
            ("prescribed_t9", selected + rates(ordered)),
            ("fixed_centre", sorted(fixed)),
            ("learned_gaze", sorted(learned)),
        ]:
            data = [r for r in ledger if r["condition"] == arm]
            require([int(r["seed_index"]) for r in data] == list(range(len(expected))), arm)
            require(rates(data) == expected, arm)

    require(round(mean(search), 6) == 0.686667, "Trial 9 search mean")
    print("Trial 9 sample       n   mean    control n   delta pp   Hedges g       U    raw p")
    for label, a, b in [
        ("selection", selected, fixed[:10]),
        ("search + selection", search + selected, fixed[:10]),
        ("May fresh", fresh[:12], fixed[:10]),
        ("May pool", selected + fresh[:12], fixed[:10]),
        ("June fresh", fresh[:30], fixed),
        ("H1", selected + fresh[:30], fixed),
        ("later pool", selected + fresh, fixed),
        ("later fresh", fresh, fixed),
        ("July vs learned", fresh, learned),
        ("pool vs learned", selected + fresh, learned),
    ]:
        df = len(a) + len(b) - 2
        sd = (((len(a) - 1) * variance(a) + (len(b) - 1) * variance(b)) / df) ** 0.5
        delta = mean(a) - mean(b)
        g = delta / sd * (1 - 3 / (4 * df - 1))
        u, p = mannwhitneyu(a, b, alternative="two-sided")
        print(
            f"{label:18} {len(a):3}  {mean(a):.6f} {mean(b):.6f} {len(b):3}"
            f" {100*delta:+9.4f} {g:+11.6f} {u:7.1f} {p:.6f}"
        )
        if label == "July vs learned":
            require(u == 6764.5 and round(p, 5) == 0.41803, label)
        if label == "H1":
            require(u == 794.5 and round(p, 6) == 0.099802, label)
            print(f"  H1 four-test adjustment as recorded: {min(1, 4*p):.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="rebuild from the original experiment root")
    parser.add_argument("--supplement", type=Path, help="cross-check per_seed_success.csv")
    options = parser.parse_args()
    if options.source:
        records = extract(options.source)
    else:
        with MANIFEST.open() as file:
            records = list(csv.DictReader(file))
    audit(records, options.supplement)
    if options.source:
        with MANIFEST.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=records[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
