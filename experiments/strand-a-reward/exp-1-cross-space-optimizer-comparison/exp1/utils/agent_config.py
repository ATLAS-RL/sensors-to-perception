"""Loader for the DQN agent hyperparameter config (audit F0).

Until 2026-07-12 the Phase 0/1/2 entry-points constructed their evaluators
WITHOUT an ``agent_config``, so ``src.training.trainer.Trainer`` saw an empty
dict, ``_flatten_agent_config`` produced nothing, and every run silently used
the bare ``DQNConfig()`` dataclass defaults. ``configs/agent/dqn.yaml`` now
documents those exact effective values, and the run/reevaluate entry-points
load it here and pass it through so the configuration is explicit and
auditable. The documented values are the dataclass defaults, so wiring this in
is a behavioural no-op (proven by ``tests/test_agent_config_noop.py``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml

# agent_config.py -> exp1/utils -> exp1 -> repo root
DEFAULT_AGENT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "agent" / "dqn.yaml"


def load_agent_config(path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Return the nested DQN agent config consumed by the exp-0 flattener.

    Fails loudly if the file is missing rather than returning an empty dict, so
    a lost config surfaces as a clean error instead of silently reintroducing
    the F0 dataclass-defaults fall-through.
    """
    cfg_path = Path(path) if path is not None else DEFAULT_AGENT_CONFIG_PATH
    with cfg_path.open() as fh:
        data = yaml.safe_load(fh)
    return data or {}
