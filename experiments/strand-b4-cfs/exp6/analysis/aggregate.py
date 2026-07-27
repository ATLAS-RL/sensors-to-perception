"""Walk a campaign's seeds/ tree and build per-condition tables."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List


def load_seeds(campaign_dir: str | Path) -> Dict[str, Dict[int, dict]]:
    """Return {condition: {seed: results}} for all per-seed results.json files."""
    root = Path(campaign_dir) / "seeds"
    if not root.exists():
        return {}
    out: Dict[str, Dict[int, dict]] = {}
    for d in root.iterdir():
        if not d.is_dir():
            continue
        name = d.name
        if "_seed_" not in name:
            continue
        cond, seed_str = name.rsplit("_seed_", 1)
        results_file = d / "results.json"
        if not results_file.exists():
            continue
        with results_file.open() as f:
            data = json.load(f)
        out.setdefault(cond, {})[int(seed_str)] = data
    return out


def seed_success_table(
    by_cond: Dict[str, Dict[int, dict]], field: str = "eval_success_rate"
) -> Dict[str, Dict[int, float]]:
    return {c: {s: r.get(field, 0.0) for s, r in seeds.items()} for c, seeds in by_cond.items()}


def summary_rows(
    by_cond: Dict[str, Dict[int, dict]], field: str = "eval_success_rate"
) -> List[Dict]:
    from .statistics import bootstrap_ci

    rows: List[Dict] = []
    for cond, seeds in by_cond.items():
        values = [r.get(field, 0.0) for r in seeds.values()]
        mean, lo, hi = bootstrap_ci(values)
        rows.append(
            {
                "condition": cond,
                "n": len(values),
                "mean": mean,
                "ci_lo": lo,
                "ci_hi": hi,
            }
        )
    return sorted(rows, key=lambda r: -r["mean"])
