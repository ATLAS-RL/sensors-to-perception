"""Per-(substrate, method) 95% bootstrap CIs on cross-substrate retrains.

Generalises `crafter_cis.py` to three substrates:
    * Crafter -- legacy, sourced from
      exp-1/tmp/phase2/<method>/seed_*/crossenv_crafter_seed_*.json
    * Procgen-Coinrun -- sourced from the Phase 3 campaign-dir layout
      exp-1/runs/<campaign>/seeds/procgen_coinrun_<method>_seed_*/results.json
    * MinAtar/Breakout -- sourced from the same campaign-dir layout
      exp-1/runs/<campaign>/seeds/minatar_breakout_<method>_seed_*/results.json

Output: figures/exp6_wc_cross_substrate_cis.csv with columns
    substrate, method, n_seeds, mean, ci_lo, ci_hi
"""

from __future__ import annotations

import argparse
import csv
import glob
import io
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

# ATLAS_ROOT is the workspace dir holding the experiment sub-projects; if unset,
# infer it as the grandparent of this repo (scripts/ -> repo -> workspace), so the
# script runs from a checkout without extra configuration (mirrors
# holm_bonferroni_grid.py).
_env_root = os.environ.get("ATLAS_ROOT", "")
ATLAS = Path(_env_root) if _env_root else Path(__file__).resolve().parents[2]
EXP1 = ATLAS / "exp-1-cross-space-optimizer-comparison"
OUT = (
    Path(__file__).resolve().parent.parent
    / "figures"
    / "exp6_wc_cross_substrate_cis.csv"
)
PHASE3_CAMPAIGN = "2026-05-03_16-23_016-phase3-cross-substrate-minatar-procgen"
# Per-substrate campaign overrides via env var. The Procgen-Coinrun rows aggregate
# across multiple campaigns (n=5 base May 5 + n=10 boost May 7) to support the
# AutoML 2026 §5 n=15 panel. Set PROCGEN_CAMPAIGNS to a colon-separated list of
# run-dir basenames to switch the procgen_coinrun rows; minatar_breakout continues
# to read from PHASE3_CAMPAIGN.
PROCGEN_CAMPAIGNS = os.environ.get(
    "PROCGEN_CAMPAIGNS",
    ":".join(
        [
            "2026-05-05_20-15_018-procgen-extended-2m-horizon",
            "2026-05-07_19-17_019-procgen-n15-boost-2m",
        ]
    ),
).split(":")

# Prefer the upstream analyze_phase1 helpers; fall back to the vendored copy in
# this repo's scripts/ so the script imports without the upstream checkout.
sys.path.insert(0, str(EXP1 / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_phase1 import bootstrap_ci  # noqa: E402

METHOD_LABEL = {
    "extrinsic_only": "Extrinsic Only",
    "random_search": "Random Search",
    "ga": "Genetic algorithm",
    "cma_es": "CMA-ES",
    "bayesian_opt": "BO-TPE",
}
METHOD_KEY = {label: key for key, label in METHOD_LABEL.items()}
ORDER = ["random_search", "extrinsic_only", "ga", "cma_es", "bayesian_opt"]
SUBSTRATES = ["crafter", "procgen_coinrun", "minatar_breakout"]
EXPECTED_N = {(substrate, method): 15 for substrate in SUBSTRATES for method in ORDER}


def crafter_fits(method: str) -> list[float]:
    pattern = str(
        EXP1 / "tmp" / "phase2" / method / "seed_*" / "crossenv_crafter_seed_*.json"
    )
    fits: list[float] = []
    for f in sorted(glob.glob(pattern)):
        d = json.loads(Path(f).read_text())
        fits.append(float(d["crossenv_fitness"]))
    return fits


def phase3_fits(substrate: str, method: str) -> list[float]:
    campaigns = (
        PROCGEN_CAMPAIGNS if substrate == "procgen_coinrun" else [PHASE3_CAMPAIGN]
    )
    fits: list[float] = []
    for campaign in campaigns:
        pattern = str(
            EXP1
            / "runs"
            / campaign
            / "seeds"
            / f"{substrate}_{method}_seed_*"
            / "results.json"
        )
        for f in sorted(glob.glob(pattern)):
            d = json.loads(Path(f).read_text())
            fits.append(float(d["crossenv_fitness"]))
    return fits


def fits_for(substrate: str, method: str) -> list[float]:
    if substrate == "crafter":
        return crafter_fits(method)
    return phase3_fits(substrate, method)


def render_csv(rows: list[dict]) -> str:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(
        stream,
        fieldnames=["substrate", "method", "n_seeds", "mean", "ci_lo", "ci_hi"],
    )
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def write_atomic(content: str) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", newline="", dir=OUT.parent, prefix=f".{OUT.name}.", delete=False
        ) as fh:
            fh.write(content)
            tmp_path = Path(fh.name)
        tmp_path.replace(OUT)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify the committed CSV without rewriting it",
    )
    args = parser.parse_args()

    rows: list[dict] = []
    rng = np.random.default_rng(0)
    for substrate in SUBSTRATES:
        for method in ORDER:
            fits = fits_for(substrate, method)
            if not fits:
                print(
                    f"[missing] {substrate}/{method} (no results.json found)",
                    file=sys.stderr,
                )
                continue
            mean = float(np.mean(fits))
            ci_lo, ci_hi = bootstrap_ci(fits, n_boot=10_000, alpha=0.05, rng=rng)
            rows.append(
                {
                    "substrate": substrate,
                    "method": METHOD_LABEL[method],
                    "n_seeds": len(fits),
                    "mean": f"{mean:.4f}",
                    "ci_lo": f"{ci_lo:.4f}",
                    "ci_hi": f"{ci_hi:.4f}",
                }
            )
            print(
                f"[ok] {substrate:18s} {METHOD_LABEL[method]:18s} n={len(fits)} "
                f"mean={mean:.4f} 95% CI [{ci_lo:.4f}, {ci_hi:.4f}]"
            )

    observed = {
        (row["substrate"], METHOD_KEY[row["method"]]): int(row["n_seeds"])
        for row in rows
    }
    errors: list[str] = []
    for key in sorted(EXPECTED_N.keys() - observed.keys()):
        errors.append(f"missing cell: {key[0]}/{key[1]}")
    for key in sorted(observed.keys() - EXPECTED_N.keys()):
        errors.append(f"unexpected cell: {key[0]}/{key[1]}")
    for key in sorted(EXPECTED_N.keys() & observed.keys()):
        if observed[key] != EXPECTED_N[key]:
            errors.append(
                f"wrong result count for {key[0]}/{key[1]}: "
                f"{observed[key]}, expected {EXPECTED_N[key]}"
            )
    if errors:
        print(
            f"\n[fatal] catalogue is incomplete; refusing to replace {OUT.name}:",
            file=sys.stderr,
        )
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1

    content = render_csv(rows)
    if args.check:
        if not OUT.exists():
            print(f"[fatal] committed output is missing: {OUT}", file=sys.stderr)
            return 1
        with OUT.open(newline="", encoding="utf-8") as fh:
            existing = fh.read()
        if existing != content:
            print(f"[fatal] committed output is stale: {OUT}", file=sys.stderr)
            return 1
        print(f"\nVerified all {len(rows)} rows in {OUT}")
        return 0

    write_atomic(content)
    print(f"\nWrote all {len(rows)} rows atomically to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
