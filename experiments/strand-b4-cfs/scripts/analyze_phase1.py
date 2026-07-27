#!/usr/bin/env python3
"""Generate the Phase-1 mean-effect + floor-lifting analysis for a campaign."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from exp6.analysis import (
    floor_lifting_table,
    load_seeds,
    pairwise_stats,
    seed_success_table,
    summary_rows,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("campaign_dir")
    ap.add_argument("--baseline", default="pixel_baseline")
    ap.add_argument("--out", default=None, help="override analysis.md path")
    args = ap.parse_args()

    root = Path(args.campaign_dir)
    if not root.exists():
        print(f"[error] {root} does not exist", file=sys.stderr)
        return 2

    by_cond = load_seeds(root)
    if not by_cond:
        print(f"[error] no seeds/results.json found under {root}", file=sys.stderr)
        return 2

    rows = summary_rows(by_cond)
    succ = seed_success_table(by_cond)
    groups = {c: list(v.values()) for c, v in succ.items()}
    pairwise = pairwise_stats(groups, reference=args.baseline)
    fl = floor_lifting_table(succ, baseline=args.baseline)

    out_md = Path(args.out or (root / "analysis.md"))
    out_json = Path(root / "analysis.json")

    lines: list = ["# Phase 1 analysis", ""]
    lines.append("## Per-condition success rate (mean, 95% bootstrap CI)\n")
    lines.append("| Condition | n | mean | CI low | CI high |")
    lines.append("|---|---:|---:|---:|---:|")
    for r in rows:
        lines.append(
            f"| {r['condition']} | {r['n']} | {r['mean']:.4f} | {r['ci_lo']:.4f} | {r['ci_hi']:.4f} |"
        )
    lines.append("")

    lines.append(f"## Pairwise vs {args.baseline} (Hedges' g + Welch-t + Holm-p)\n")
    lines.append("| Condition | n_a | mean_a | g vs baseline | Welch t | p | p_holm |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    means = {c: float(np.mean(list(v.values()))) if v else 0.0 for c, v in succ.items()}
    for r in pairwise:
        c = r["a"]
        lines.append(
            f"| {c} | {len(succ[c])} | {means[c]:.4f} | {r['g']:+.3f} | {r['t']:+.3f} | {r['p']:.4f} | {r['p_holm']:.4f} |"
        )
    lines.append("")

    lines.append(f"## Floor-lifting: per-seed $r(\\text{{{args.baseline}}}, \\Delta)$\n")
    lines.append("| Condition | n | r | p | Δ mean | Δ lower half | Δ upper half |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for f in fl:
        lines.append(
            f"| {f['condition']} | {f['n']} | {f['r']:+.3f} | {f['r_p']:.4f} | "
            f"{f['delta_mean']:+.4f} | {f['delta_lower_half']:+.4f} | {f['delta_upper_half']:+.4f} |"
        )
    lines.append("")

    out_md.write_text("\n".join(lines), encoding="utf-8")
    with out_json.open("w") as f:
        json.dump(
            {"summary": rows, "pairwise": pairwise, "floor_lifting": fl},
            f,
            indent=2,
        )
    print(f"[ok] wrote {out_md}")
    print(f"[ok] wrote {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
