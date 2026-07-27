"""Campaign-id derivation from CWD.

A campaign corresponds to a ``runs/YYYY-MM-DD_HH-MM_description/`` directory
in a thesis sub-project. When the user enqueues from inside that directory,
derive the campaign id from the path so the UI can group the sweep together
without the user having to pass ``--campaign`` every time.
"""

from __future__ import annotations

import re
from pathlib import Path

_RUNS_RE = re.compile(r"(?:^|/)runs/(?P<cid>[^/]+)(?:/|$)")

UNCATEGORIZED = "(uncategorized)"


def derive_campaign_id(explicit: str | None, cwd: Path | None = None) -> str | None:
    """Return campaign id from an explicit flag, else from CWD, else None.

    - Explicit value always wins (even if empty string is coerced to None
      to avoid footguns).
    - CWD match picks the segment after ``runs/``; nested paths further in
      still resolve to the same campaign.
    """
    if explicit:
        return explicit
    cwd = cwd if cwd is not None else Path.cwd()
    m = _RUNS_RE.search(str(cwd))
    return m.group("cid") if m else None
