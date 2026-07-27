"""Analyze a Crafter cross-environment replication campaign.

Loads both arms' ``results.json`` across a campaign's ``seeds/`` dirs and
reports the prescribed_t9 vs fixed_centre contrast on ``eval_success_rate``
(mean, paired diff, bootstrap CI, Hedges' g, paired-Wilcoxon p) plus the
distinct-achievement count per arm. Runnable on partial data (pilot n=2/arm).

Usage::

    python scripts/analyze_crossenv.py runs/2026-06-20_12-00_crossenv-pilot
    python scripts/analyze_crossenv.py runs/<campaign>/seeds   # seeds dir directly
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

try:
    from atlas_commons.stats import bootstrap_ci, cohens_d_hedges, paired_wilcoxon

    _HAVE_STATS = True
except Exception:  # pragma: no cover - analysis convenience only
    _HAVE_STATS = False

ARMS = ["prescribed_t9", "fixed_centre"]


def _find_seed_dirs(root: Path):
    """Yield per-seed result.json paths under a campaign or seeds dir."""
    seeds_root = root / "seeds" if (root / "seeds").is_dir() else root
    return sorted(seeds_root.glob("*/results.json"))


def _arm_of(seed_dir_name: str) -> str:
    """Map a seed dir name like ``prescribed_t9_seed_0042`` to its arm."""
    for arm in ARMS:
        if seed_dir_name.startswith(arm):
            return arm
    return "unknown"


def _load(root: Path):
    by_arm = defaultdict(list)
    for rp in _find_seed_dirs(root):
        arm = _arm_of(rp.parent.name)
        with rp.open() as f:
            data = json.load(f)
        by_arm[arm].append(data)
    return by_arm


def _distinct_achievements(seed_results) -> int:
    """Count distinct achievements ever unlocked across this arm's seeds."""
    seen = set()
    for r in seed_results:
        for name, count in (r.get("achievements") or {}).items():
            if count and count > 0:
                seen.add(name)
        # Fall back to per-eval inventory if present.
    return len(seen)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 2)[0])
    parser.add_argument("campaign", help="campaign dir (or its seeds/ dir)")
    args = parser.parse_args()

    root = Path(args.campaign)
    if not root.exists():
        raise SystemExit(f"Campaign path not found: {root}")

    by_arm = _load(root)
    print("=" * 72)
    print(f"Crafter cross-env analysis: {root}")
    print("=" * 72)

    summary = {}
    for arm in ARMS:
        results = by_arm.get(arm, [])
        succ = np.array([r["eval_success_rate"] for r in results], dtype=float)
        summary[arm] = succ
        n = len(succ)
        mean = float(succ.mean()) if n else float("nan")
        line = f"{arm:>14}: n={n:>2}  success_rate mean={mean:.4f}"
        if n >= 2 and _HAVE_STATS:
            lo, hi = bootstrap_ci(succ)
            line += f"  95%CI=[{lo:.4f}, {hi:.4f}]"
        line += f"  distinct_achievements={_distinct_achievements(results)}"
        print(line)

    a, b = summary.get(ARMS[0]), summary.get(ARMS[1])
    if a is not None and b is not None and len(a) and len(b):
        diff = float(a.mean() - b.mean())
        print("-" * 72)
        print(f"prescribed_t9 - fixed_centre (mean success): {diff:+.4f}")
        n_paired = min(len(a), len(b))
        if n_paired >= 2 and _HAVE_STATS:
            ap, bp = a[:n_paired], b[:n_paired]
            g = cohens_d_hedges(ap, bp)
            try:
                _, p = paired_wilcoxon(ap, bp)
                p_str = f"{p:.4f}"
            except Exception:
                p_str = "n/a"
            print(f"  paired n={n_paired}  Hedges_g={g:+.3f}  paired-Wilcoxon p={p_str}")
        elif not _HAVE_STATS:
            print("  (install atlas-commons for CI / effect-size / paired test)")

    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
