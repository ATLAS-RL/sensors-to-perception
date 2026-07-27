#!/usr/bin/env python3
"""Enqueue only the tasks from a tasks.txt whose output-dir has no results.json.

Wrapper around `odysseus enqueue` that is idempotent: re-running skips any
seed that already produced a results.json on disk.
"""

from __future__ import annotations

import argparse
import re
import shlex
import subprocess
import sys
from pathlib import Path

PROJECT = "exp-6-cortical-frequency-scaffolding"


def _extract_output_dir(line: str) -> str | None:
    m = re.search(r'--output-dir\s+"([^"]+)"|--output-dir\s+(\S+)', line)
    if not m:
        return None
    return m.group(1) or m.group(2)


def _worker_to_mac_path(p: str) -> str:
    """Map /mnt/mac/... or /mac/... (worker view) → /Users/ivantha/... (Mac view)."""
    for prefix in ("/mnt/mac/workspace/atlas-rl/", "/mac/workspace/atlas-rl/"):
        if p.startswith(prefix):
            return "/Users/ivantha/workspace/atlas-rl/" + p[len(prefix) :]
    return p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks_file")
    ap.add_argument("--priority", type=int, default=5)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    lines = [ln.strip() for ln in Path(args.tasks_file).read_text().splitlines() if ln.strip()]
    missing: list[str] = []
    skipped = 0
    for line in lines:
        worker_out = _extract_output_dir(line)
        if worker_out is None:
            missing.append(line)  # can't tell, err on the side of enqueue
            continue
        mac_out = _worker_to_mac_path(worker_out)
        results = Path(mac_out) / "results.json"
        if results.exists():
            skipped += 1
        else:
            missing.append(line)

    print(f"{len(lines)} total, {skipped} already done, {len(missing)} to enqueue", flush=True)
    for line in missing:
        cmd = [
            "odysseus",
            "enqueue",
            "--project",
            PROJECT,
            "--priority",
            str(args.priority),
            "--",
            *shlex.split(line),
        ]
        if args.dry_run:
            print("[dry]", " ".join(shlex.quote(c) for c in cmd[:8]), "...")
            continue
        rc = subprocess.run(cmd, check=False).returncode
        if rc != 0:
            print(f"[err] enqueue failed rc={rc}: {line[:80]}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
