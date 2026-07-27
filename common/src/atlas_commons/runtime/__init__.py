"""Runtime utilities — logging, run-tracking, seeding, WandB, device."""

from .device import pick_device
from .logging import MetricTracker, get_logger, log_to_seed_dir, setup_logging
from .progress import SIDECAR_FILENAME, ProgressWriter
from .run_paths import (
    campaign_dir,
    campaign_from_env,
    project_root,
    runs_root,
    seed_dir,
    write_campaign_artifacts,
    write_seed_metadata,
)
from .seed_lists import BASE_SEEDS, PHASE1_SEEDS, seed_list
from .seeds import seed_everything
from .wandb import (
    finalize_seed,
    finish_wandb_run,
    get_system_metadata,
    init_wandb_run,
    make_logged_eval_fn,
)

__all__ = [
    "setup_logging",
    "get_logger",
    "log_to_seed_dir",
    "MetricTracker",
    "project_root",
    "runs_root",
    "campaign_dir",
    "seed_dir",
    "write_seed_metadata",
    "write_campaign_artifacts",
    "campaign_from_env",
    "seed_everything",
    "BASE_SEEDS",
    "PHASE1_SEEDS",
    "seed_list",
    "init_wandb_run",
    "finish_wandb_run",
    "finalize_seed",
    "get_system_metadata",
    "make_logged_eval_fn",
    "pick_device",
    "ProgressWriter",
    "SIDECAR_FILENAME",
]
