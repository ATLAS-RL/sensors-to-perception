#!/usr/bin/env python3
"""Phase-2 trial ranking and seed-spread analysis."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import stdev


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("campaign_dir")
    args = ap.parse_args()

    root = Path(args.campaign_dir)
    trials_jsonl = root / "trials.jsonl"
    if not trials_jsonl.exists():
        print(f"[error] {trials_jsonl} missing", file=sys.stderr)
        return 2
    rows = []
    with trials_jsonl.open() as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
    rows.sort(key=lambda r: -float(r.get("fitness", 0.0)))

    lines = [
        "# Phase 2 trials",
        "",
        "| Rank | Trial | Fitness | Spread | Params |",
        "|---:|---:|---:|---:|---|",
    ]
    for rank, r in enumerate(rows, 1):
        per_seed = r.get("per_seed_fitness", []) or [r["fitness"]]
        spread = float(stdev(per_seed)) if len(per_seed) >= 2 else 0.0
        params_str = ", ".join(f"{k}={v:.3f}" for k, v in r["params"].items())
        lines.append(
            f"| {rank} | {r['trial']} | {r['fitness']:.4f} | {spread:.4f} | {params_str} |"
        )
    out = root / "analysis.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"[ok] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
