"""Strip --wandb / --wandb-project / --wandb-tags flags from staged odysseus YAMLs.

Workaround for apparent WandB Go-client memory leak that caused RAM usage to
creep ~0.3 GB/task/hour on worker-1, eventually OOM-killing tasks even at
5-concurrent. Sacrificing WandB logs for these runs; results.json still captures
all we need for paper-grade analysis (anytime curves are in history[].fitness).

Usage:
    uv run python scripts/strip_wandb.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

STAGE_DIR = Path.home() / ".odysseus" / "queue" / "staging"


def main() -> int:
    # `-tags` is a leftover from a buggy earlier sed pass where
    # `--wandb-tags X` got half-stripped into orphan `-tags X` — include here so
    # future runs of this script also catch that case.
    drop_with_arg = {"--wandb-project", "--wandb-tags", "-tags"}
    drop_flag = {"--wandb"}
    count = 0
    for f in sorted(STAGE_DIR.glob("*.yaml")):
        with open(f) as fp:
            d = yaml.safe_load(fp)
        cmd = " ".join(d["command"].split())  # flatten multi-line
        toks = cmd.split()
        out: list[str] = []
        i = 0
        while i < len(toks):
            if toks[i] in drop_flag:
                i += 1
            elif toks[i] in drop_with_arg:
                i += 2  # skip flag + value
            else:
                out.append(toks[i])
                i += 1
        d["command"] = " ".join(out)
        with open(f, "w") as fp:
            yaml.safe_dump(d, fp, sort_keys=False)
        count += 1
    print(f"stripped wandb flags from {count} staged yamls in {STAGE_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
