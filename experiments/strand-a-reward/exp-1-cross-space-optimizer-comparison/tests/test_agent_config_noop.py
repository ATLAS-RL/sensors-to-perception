"""Audit F0 no-op proof.

Loading ``configs/agent/dqn.yaml`` and flattening it through the exp-0 trainer
(``Trainer._flatten_agent_config``) must reproduce the bare ``DQNConfig()``
dataclass defaults exactly. Until 2026-07-12 the Phase 0/1/2 evaluators were
built without an ``agent_config`` and every run used ``DQNConfig()`` defaults;
the yaml now documents those values and the entry-points pass it through. This
test guarantees that wiring is a behavioural no-op.

CPU-only: imports torch (via the DQN agent module) but needs no GPU, no craftax,
and no JAX.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

from exp0.agents.dqn_agent import DQNConfig
from exp0.training.trainer import Trainer

from exp1.utils.agent_config import load_agent_config

# Every DQNConfig field that _flatten_agent_config is capable of populating from
# the nested agent_config. input_channels/height/width, num_actions, device, and
# the PER / encoder_type fields are intentionally excluded (env-derived or not
# mapped by the flattener).
FLATTENED_KEYS = {
    "encoder_feature_dim",
    "conv_channels",
    "kernel_sizes",
    "strides",
    "hidden_dims",
    "dueling",
    "noisy",
    "learning_rate",
    "gamma",
    "batch_size",
    "buffer_size",
    "learning_starts",
    "train_frequency",
    "gradient_steps",
    "target_update_frequency",
    "tau",
    "epsilon_start",
    "epsilon_end",
    "epsilon_decay_steps",
    "double_dqn",
}


def _flatten_yaml() -> dict:
    agent_config = load_agent_config()
    # Call the real flattener with a lightweight stand-in for the Trainer, since
    # it reads nothing but self.agent_config.
    return Trainer._flatten_agent_config(SimpleNamespace(agent_config=agent_config))


def _dqnconfig_from_yaml() -> DQNConfig:
    flat = _flatten_yaml()
    # Mirror Trainer.setup_for_chromosome: keep only keys DQNConfig accepts.
    kwargs = {k: v for k, v in flat.items() if hasattr(DQNConfig, k)}
    return DQNConfig(**kwargs)


def test_yaml_flatten_matches_bare_dqnconfig():
    """The documented yaml, flattened, equals the defaults every run actually used."""
    from_yaml = _dqnconfig_from_yaml()
    bare = DQNConfig()
    diffs = {
        f.name: (getattr(from_yaml, f.name), getattr(bare, f.name))
        for f in dataclasses.fields(DQNConfig)
        if getattr(from_yaml, f.name) != getattr(bare, f.name)
    }
    assert from_yaml == bare, f"agent_config yaml is NOT a no-op; field diffs: {diffs}"


def test_yaml_populates_every_flattenable_key():
    """Guard against a trivially-passing no-op (an empty yaml would also match
    defaults): the yaml must actually drive every key the flattener can map."""
    flat = _flatten_yaml()
    missing = FLATTENED_KEYS - set(flat)
    assert not missing, f"yaml failed to populate flattener keys: {sorted(missing)}"
