"""Filesystem progress sidecar for the odysseus dispatcher.

Trainers write a tiny JSON file under their per-seed output directory; the
odysseus supervisor SSH-reads it on its monitor tick and stamps the live
``progress_step / progress_total / progress_updated_at`` fields onto the
task YAML. The dashboard's percent bar + ETA come from those fields.

Usage::

    from atlas_commons.runtime import ProgressWriter

    pw = ProgressWriter(output_dir=args.output_dir, total=args.total_steps)
    for step in range(args.total_steps):
        ...
        pw.update(step + 1)        # throttled to once per 5 s
    pw.update(args.total_steps, force=True)  # final flush

The writer is intentionally fault-tolerant: it never raises into the
training loop. Disk-full, missing parent directory, racing reader — every
failure is swallowed (and optionally logged at debug). Progress display is
a convenience, not a correctness path.

Sidecar path convention: ``<output_dir>/.odysseus_progress.json``. The
leading dot keeps it out of casual ``ls`` output and keeps it from
colliding with experiment-owned filenames inside the seed dir.

Schema (version 1)::

    {
      "schema_version": 1,
      "step": <int>,
      "total": <int>,
      "runtime_s": <float>,
      "updated_at": "<ISO-8601 UTC>"
    }

``runtime_s`` is wall-clock seconds since the writer was constructed —
the dashboard's ETA = ``(total - step) * runtime_s / step``. Restarting
training (e.g., after a preempt-and-requeue) constructs a new writer and
restarts the runtime; that matches the actual progress-of-this-run
semantics callers want for ETA.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

SIDECAR_FILENAME = ".odysseus_progress.json"
"""Canonical sidecar filename. Read by ``odysseus.sidecar_progress``."""

SCHEMA_VERSION = 1


class ProgressWriter:
    """Atomic, throttled progress sidecar writer.

    ``throttle_s`` controls the minimum gap between disk writes. Calls that
    arrive inside the throttle window are silently dropped (the in-memory
    state still advances; only the disk write is skipped). Pass
    ``force=True`` on a write to bypass the throttle — appropriate for the
    final write at end-of-training so the dashboard reaches 100 %.

    ``total`` is captured at construction so callers don't have to repeat
    it on every ``update`` call. It can still be overridden per-call (e.g.
    a trainer that learns the total dynamically).

    The output directory is created if it doesn't already exist. If the
    directory cannot be created (permission, EROFS), the writer enters a
    silent-failure mode and every subsequent call is a no-op — training
    must not be blocked by progress-display infrastructure.
    """

    def __init__(
        self,
        output_dir: os.PathLike[str] | str | None,
        *,
        total: int,
        throttle_s: float = 5.0,
    ) -> None:
        self._total = int(total)
        self._throttle_s = float(throttle_s)
        self._last_write_at: float = 0.0
        self._started_at: float = time.monotonic()
        self._disabled = False
        self._path: Optional[Path] = None

        if output_dir is None:
            self._disabled = True
            return

        try:
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            self._path = out / SIDECAR_FILENAME
        except OSError as e:
            logger.debug("ProgressWriter disabled (mkdir failed): %s", e)
            self._disabled = True

    @property
    def path(self) -> Optional[Path]:
        """The sidecar path, or ``None`` if the writer is disabled."""
        return self._path

    def update(
        self,
        step: int,
        total: Optional[int] = None,
        *,
        force: bool = False,
    ) -> None:
        """Write step/total to the sidecar, throttled to one write per ``throttle_s``.

        ``force=True`` bypasses the throttle. ``total`` overrides the
        constructor value if passed. Errors are swallowed.
        """
        if self._disabled or self._path is None:
            return
        now = time.monotonic()
        if not force and (now - self._last_write_at) < self._throttle_s:
            return
        eff_total = self._total if total is None else int(total)
        payload = {
            "schema_version": SCHEMA_VERSION,
            "step": int(step),
            "total": eff_total,
            "runtime_s": round(now - self._started_at, 3),
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        try:
            self._atomic_write(self._path, json.dumps(payload))
            self._last_write_at = now
        except OSError as e:
            logger.debug("ProgressWriter write failed: %s", e)

    @staticmethod
    def _atomic_write(target: Path, contents: str) -> None:
        """Write ``contents`` to ``target`` atomically via tempfile + replace.

        The tempfile is created in ``target.parent`` so the final rename is
        a same-filesystem operation (cross-device renames are not atomic
        on POSIX). The fd is closed before the rename to keep Windows
        compatible — though atlas-rl runs Linux/Mac only, the cost is nil.
        """
        parent = target.parent
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=str(parent),
            prefix=".odysseus_progress.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp.write(contents)
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp_path = tmp.name
        os.replace(tmp_path, target)
