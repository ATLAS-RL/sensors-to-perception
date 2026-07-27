"""Phase 3 analysis: winner's-curse gap table.

Reads tmp/phase3/reeval_results.json and produces a table comparable to
exp-1's Table 3 (winner's-curse gap at h=100 and h=200).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

PHASE3_PATH = Path("tmp/phase3/reeval_results.json")


def main() -> None:
    if not PHASE3_PATH.exists():
        print(f"No Phase 3 results at {PHASE3_PATH}")
        return

    with open(PHASE3_PATH) as f:
        results = json.load(f)

    print("# Phase 3 — Winner's-curse gap table\n")
    print(
        "| rank | original fitness | reeval mean | gap | fovea_radius | base_blur | peripheral_blur |"
    )
    print("|---|---|---|---|---|---|---|")

    for r in results:
        d = r["decoded"]
        reeval_succ = float(np.mean([re["mean_success"] for re in r["reevals"]]))
        gap = r["winners_curse_gap"]
        print(
            f"| #{r['rank']} | -- | {reeval_succ:.4f} | {gap:+.4f} | "
            f"{d['fovea_radius']:.2f} | {d['base_blur']:.3f} | {d['peripheral_blur']:.2f} |"
        )


if __name__ == "__main__":
    main()
