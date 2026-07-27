#!/usr/bin/env python3
"""Phase-3 reeval analysis: winner's-curse gaps + rank flip."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("campaign_dir")
    args = ap.parse_args()

    root = Path(args.campaign_dir)
    reeval_file = root / "reeval.json"
    if not reeval_file.exists():
        print(f"[error] {reeval_file} missing", file=sys.stderr)
        return 2

    with reeval_file.open() as f:
        rows = json.load(f)

    pre_rank = {
        r["trial"]: rank
        for rank, r in enumerate(sorted(rows, key=lambda x: -x["phase2_fitness"]), 1)
    }
    rows.sort(key=lambda r: -r["reeval_mean"])

    lines = [
        "# Phase 3 winner's-curse reeval",
        "",
        "| Rank post | Rank pre | Trial | Phase2 fitness | Reeval mean | Gap | n | Params |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for rank, r in enumerate(rows, 1):
        params_str = ", ".join(f"{k}={v:.3f}" for k, v in r["params"].items())
        lines.append(
            f"| {rank} | {pre_rank[r['trial']]} | {r['trial']} | "
            f"{r['phase2_fitness']:.4f} | {r['reeval_mean']:.4f} | "
            f"{r['gap']:+.4f} | {len(r['reeval_fitnesses'])} | {params_str} |"
        )

    mean_gap = sum(r["gap"] for r in rows) / max(1, len(rows))
    lines.append("")
    lines.append(f"**Mean winner's-curse gap:** {mean_gap:+.4f}")
    rank_flipped = pre_rank[rows[0]["trial"]] != 1
    lines.append(
        f"**Rank flip:** {'YES' if rank_flipped else 'NO'} "
        f"(post-reeval #1 was pre-reeval #{pre_rank[rows[0]['trial']]})"
    )

    out = root / "analysis.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"[ok] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
