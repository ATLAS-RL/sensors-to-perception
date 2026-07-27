"""Campaign and seed directory helpers.

Implements the ``runs/YYYY-MM-DD_HH-MM_description/seeds/<condition>_seed_<NNNN>/``
layout shared across atlas-rl sub-projects. ``project_root()`` is parameterised
so it works inside any consumer repo without relying on its own ``__file__``
location — it walks up from the caller's CWD (or ``ATLAS_PROJECT_ROOT``) until
it finds a ``pyproject.toml``.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import socket
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


def project_root(repo_name: Optional[str] = None) -> Path:
    """Resolve the consumer repo's root.

    Walks up from ``ATLAS_PROJECT_ROOT`` env var if set, else from
    ``Path.cwd()``, until a directory containing ``pyproject.toml`` is found.
    If ``repo_name`` is provided, asserts it matches the discovered project's
    ``[project] name`` (best-effort; silently skips on parse failure).
    """
    start = Path(os.environ.get("ATLAS_PROJECT_ROOT") or Path.cwd()).resolve()
    for candidate in [start, *start.parents]:
        if (candidate / "pyproject.toml").exists():
            if repo_name:
                _assert_repo_name(candidate / "pyproject.toml", repo_name)
            return candidate
    raise RuntimeError(f"project_root: no pyproject.toml found walking up from {start}")


def _assert_repo_name(pyproject: Path, expected: str) -> None:
    try:
        text = pyproject.read_text()
    except OSError:
        return
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("name") and "=" in line:
            actual = line.split("=", 1)[1].strip().strip('"').strip("'")
            if actual != expected:
                logger.warning(
                    "project_root repo_name mismatch: expected %r, found %r",
                    expected,
                    actual,
                )
            return


def runs_root() -> Path:
    """``<project>/runs/``."""
    root = project_root() / "runs"
    root.mkdir(parents=True, exist_ok=True)
    return root


def campaign_dir(description: str, timestamp: Optional[datetime] = None) -> Path:
    """Return ``<project>/runs/YYYY-MM-DD_HH-MM_description/``, creating it.

    If a directory matching ``*_description`` already exists for the current day,
    reuse it — re-dispatches and single-seed invocations should append to the
    same campaign rather than create siblings.
    """
    ts = timestamp or datetime.now()
    day = ts.strftime("%Y-%m-%d")
    existing = sorted(runs_root().glob(f"{day}_*_{description}"))
    if existing:
        return existing[-1]
    dir_name = ts.strftime(f"%Y-%m-%d_%H-%M_{description}")
    path = runs_root() / dir_name
    path.mkdir(parents=True, exist_ok=True)
    (path / "seeds").mkdir(exist_ok=True)
    return path


def seed_dir(campaign: Path, condition: str, seed: int) -> Path:
    """Return ``<campaign>/seeds/<condition>_seed_<NNNN>/``, creating it."""
    safe_cond = condition.replace("/", "_").replace(" ", "_")
    path = campaign / "seeds" / f"{safe_cond}_seed_{seed:04d}"
    (path / "logs").mkdir(parents=True, exist_ok=True)
    (path / "checkpoints").mkdir(parents=True, exist_ok=True)
    return path


def _git_hash(cwd: Optional[Path] = None) -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=cwd or project_root(),
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _git_diff(cwd: Optional[Path] = None) -> str:
    try:
        return subprocess.check_output(
            ["git", "diff", "HEAD"],
            cwd=cwd or project_root(),
            stderr=subprocess.DEVNULL,
        ).decode()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def _config_to_yaml(resolved_config: Any) -> Optional[str]:
    """Serialise a Hydra DictConfig, plain dict, or None to YAML text.

    Returns None if ``resolved_config`` is None.
    """
    if resolved_config is None:
        return None

    try:
        from omegaconf import DictConfig, OmegaConf

        if isinstance(resolved_config, DictConfig):
            try:
                return OmegaConf.to_yaml(resolved_config, resolve=True)
            except Exception:
                # Hydra-only resolvers (e.g. ${now:}) absent outside hydra.main.
                return OmegaConf.to_yaml(resolved_config, resolve=False)
    except ImportError:
        pass

    if isinstance(resolved_config, dict):
        import yaml

        return yaml.safe_dump(resolved_config, sort_keys=False)

    try:
        from omegaconf import OmegaConf

        return OmegaConf.to_yaml(OmegaConf.create(resolved_config), resolve=False)
    except ImportError as exc:
        raise TypeError(
            f"write_campaign_artifacts: cannot serialise config of type "
            f"{type(resolved_config).__name__} without omegaconf installed"
        ) from exc


def write_campaign_artifacts(campaign: Path, resolved_config: Any = None) -> None:
    """Write ``config.yaml``, ``env.lock``, ``diff.patch`` at the campaign root.

    No-ops for artifacts that already exist — subsequent dispatches into the
    same campaign will not clobber the original config. ``resolved_config``
    accepts an OmegaConf DictConfig, a plain dict, or None (skip config dump).
    """
    config_path = campaign / "config.yaml"
    if not config_path.exists():
        yaml_text = _config_to_yaml(resolved_config)
        if yaml_text is not None:
            config_path.write_text(yaml_text)

    env_src = project_root() / "uv.lock"
    env_dst = campaign / "env.lock"
    if env_src.exists() and not env_dst.exists():
        shutil.copy2(env_src, env_dst)

    diff_path = campaign / "diff.patch"
    if not diff_path.exists():
        diff = _git_diff()
        if diff.strip():
            diff_path.write_text(diff)


def _read_existing_metadata(meta_path: Path) -> Optional[Dict[str, Any]]:
    """Read ``metadata.json`` defensively. Return None if unreadable.

    CIFS-mounted shares can leave NUL-padded files after killed processes
    (file size grows but bytes past the last flush are zero). Treat any
    JSON / Unicode decode error as "no prior metadata" so the next write
    can replace the corrupt file in-place.
    """
    if not meta_path.exists():
        return None
    try:
        return json.loads(meta_path.read_text())
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        logger.warning(
            "metadata.json at %s is unreadable (%s); overwriting",
            meta_path,
            exc.__class__.__name__,
        )
        return None


def write_seed_metadata(
    seed_path: Path,
    condition: str,
    seed: int,
    wandb_run: Optional[Any] = None,
    status: str = "running",
    extras: Optional[Dict[str, Any]] = None,
) -> Path:
    """Create/update ``<seed_dir>/metadata.json``.

    Preserves ``start_time`` from any existing valid file; overwrites
    ``status`` and merges any ``extras``. ``end_time`` is set automatically
    when status is ``completed`` or ``failed``. Corrupt / NUL-padded
    metadata files (CIFS killed-run artefacts) are silently overwritten.
    """
    meta_path = seed_path / "metadata.json"
    existing = _read_existing_metadata(meta_path)
    if existing is not None:
        meta = existing
    else:
        meta = {
            "condition": condition,
            "seed": seed,
            "hostname": socket.gethostname(),
            "git_hash": _git_hash(),
            "start_time": datetime.now().isoformat(timespec="seconds"),
        }

    if wandb_run is not None:
        meta["wandb_run_id"] = getattr(wandb_run, "id", None)
        meta["wandb_url"] = getattr(wandb_run, "url", None)
        meta["wandb_name"] = getattr(wandb_run, "name", None)
        meta["wandb_project"] = getattr(wandb_run, "project", None)

    meta["status"] = status
    if status in ("completed", "failed"):
        meta["end_time"] = datetime.now().isoformat(timespec="seconds")

    if extras:
        meta.update(extras)

    meta_path.write_text(json.dumps(meta, indent=2, default=str))
    return meta_path


def campaign_from_env(fallback_description: str) -> Path:
    """Resolve a campaign dir from ``ATLAS_CAMPAIGN_DIR`` if set, else create one.

    Dispatched tasks all share one campaign — the dispatcher sets the env var
    so every child invocation writes into the same directory. Relative paths
    are resolved against the project root.
    """
    env_path = os.environ.get("ATLAS_CAMPAIGN_DIR")
    if env_path:
        path = Path(env_path)
        if not path.is_absolute():
            path = project_root() / path
        path.mkdir(parents=True, exist_ok=True)
        (path / "seeds").mkdir(exist_ok=True)
        return path
    return campaign_dir(fallback_description)
