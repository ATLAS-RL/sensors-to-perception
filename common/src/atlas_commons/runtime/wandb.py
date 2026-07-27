"""WandB run lifecycle helpers integrated with the per-seed metadata schema.

``init_wandb_run`` initializes a W&B run with the workspace conventions
(group=condition, job_type=experiment_name, name=condition/seed_NNNN) and,
if a ``seed_dir`` is provided, stamps the run's id / url / name into
``<seed_dir>/metadata.json`` so the on-disk artefacts cross-reference the
W&B UI without needing the run open.
"""

from __future__ import annotations

import platform
import socket
import subprocess
from typing import Any, Callable, Dict, List, Optional

from .run_paths import write_seed_metadata


def get_system_metadata() -> Dict[str, Any]:
    """Collect system metadata for WandB run config / metadata.json extras."""
    meta: Dict[str, Any] = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
    }

    try:
        import torch

        meta["torch_version"] = torch.__version__
        if torch.cuda.is_available():
            meta["gpu_name"] = torch.cuda.get_device_name(0)
            meta["gpu_count"] = torch.cuda.device_count()
        else:
            meta["gpu_name"] = "none"
            meta["gpu_count"] = 0
    except ImportError:
        meta["torch_version"] = "not installed"
        meta["gpu_name"] = "none"
        meta["gpu_count"] = 0

    try:
        meta["git_hash"] = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        meta["git_hash"] = "unknown"

    try:
        import wandb

        meta["wandb_version"] = wandb.__version__
    except ImportError:
        meta["wandb_version"] = "not installed"

    return meta


def init_wandb_run(
    project: str,
    experiment_name: str,
    method_or_condition: str,
    seed: int,
    config: Dict[str, Any],
    notes: Optional[str] = None,
    extra_tags: Optional[List[str]] = None,
    enabled: bool = True,
    output_dir: Optional[str] = None,
    seed_dir: Optional[Any] = None,
) -> Optional[Any]:
    """Initialise a WandB run for a single (method/condition, seed) pair.

    Returns the ``wandb.Run`` object, or ``None`` if ``enabled`` is False.

    If ``seed_dir`` is provided, writes ``<seed_dir>/metadata.json`` with
    the W&B run id / url / name and system identity so the on-disk artifacts
    can be cross-referenced with the W&B run without opening the UI.
    """
    if not enabled:
        if seed_dir is not None:
            write_seed_metadata(
                seed_dir,
                condition=method_or_condition,
                seed=seed,
                wandb_run=None,
                status="running",
                extras={"wandb_enabled": False},
            )
        return None

    import wandb

    tags = [experiment_name, method_or_condition, f"seed_{seed}"]
    if extra_tags:
        tags.extend(extra_tags)

    merged_config = {**config, "system": get_system_metadata()}

    run = wandb.init(
        project=project,
        group=method_or_condition,
        job_type=experiment_name,
        name=f"{method_or_condition}/seed_{seed:04d}",
        config=merged_config,
        tags=tags,
        notes=notes,
        dir=output_dir,
        reinit=True,
    )

    if seed_dir is not None:
        write_seed_metadata(
            seed_dir,
            condition=method_or_condition,
            seed=seed,
            wandb_run=run,
            status="running",
        )

    return run


def finish_wandb_run(run: Optional[Any]) -> None:
    """Finish a WandB run if it is not None."""
    if run is not None:
        run.finish()


def finalize_seed(
    seed_dir: Any,
    condition: str,
    seed: int,
    wandb_run: Optional[Any],
    status: str = "completed",
    final_metrics: Optional[Dict[str, Any]] = None,
) -> None:
    """Finish the W&B run and stamp ``metadata.json`` with end_time + status."""
    extras: Dict[str, Any] = {}
    if final_metrics:
        extras["final_metrics"] = final_metrics

    write_seed_metadata(
        seed_dir,
        condition=condition,
        seed=seed,
        wandb_run=wandb_run,
        status=status,
        extras=extras,
    )
    if wandb_run is not None:
        wandb_run.finish()


def make_logged_eval_fn(
    inner: Callable[[Any], Any],
    wandb_run: Optional[Any],
    counter: List[int],
    *,
    extract: Callable[[Any], Dict[str, Any]],
    extra: Optional[Dict[str, Any]] = None,
) -> Callable[[Any], Any]:
    """Wrap an evaluation fn so each call emits one W&B step (dashboard ``_step``).

    The odysseus dashboard reads ``run.summary._step`` to advance its progress
    bar, so a run that only logs after ``optimize()`` returns shows no progress.
    Wrapping the optimizer's ``eval_fn`` emits a ``wandb_run.log({...}, step=N)``
    per evaluation, keeping ``_step`` live while ``state == "running"``.

    Args:
        inner: the evaluation callable to wrap; its return value is forwarded
            unchanged so downstream history/accounting is unaffected.
        wandb_run: the active W&B run (or ``None`` to disable logging, in which
            case the wrapper is a transparent pass-through).
        counter: a 1-element list holding the monotonic step. Pass the *same*
            list to multiple wrappers (e.g. high/low fidelity) so their
            interleaved ``step=`` values stay strictly increasing, as W&B
            requires.
        extract: maps an eval result to a dict of scalar metrics to log.
        extra: optional static fields merged into every payload (e.g.
            ``{"fidelity": "high"}``).
    """

    def logged(x: Any) -> Any:
        counter[0] += 1
        result = inner(x)
        if wandb_run is not None:
            metrics: Dict[str, Any] = {"eval_idx": counter[0], **extract(result)}
            if extra:
                metrics.update(extra)
            wandb_run.log(metrics, step=counter[0])
        return result

    return logged
