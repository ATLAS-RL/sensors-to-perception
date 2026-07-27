"""Config composition for the (non-Hydra) cross-env entry-points.

``run_crossenv.py`` and ``quick_test.py`` parse odysseus-style ``key=value``
tokens with argparse, so they compose the config with plain OmegaConf instead of
Hydra. We therefore strip Hydra-only artifacts that OmegaConf cannot resolve:

  * the ``defaults`` list (meaningful only to Hydra's loader), and
  * ``experiment.output_dir`` / the ``hydra`` block, which use Hydra's ``${now:}``
    resolver (unregistered under plain OmegaConf). The cross-env path passes the
    real output dir explicitly via ``--output-dir``, so these are unused.
"""

from __future__ import annotations

from pathlib import Path

from omegaconf import DictConfig, OmegaConf

CONFIGS = Path(__file__).resolve().parent.parent.parent / "configs"


def load_crossenv_config(configs_dir: Path = CONFIGS) -> DictConfig:
    """Compose the merged cross-env DictConfig (agent + reward + task + top-level)."""
    default = OmegaConf.load(configs_dir / "default.yaml")
    agent = OmegaConf.load(configs_dir / "agent" / "dqn.yaml")
    reward = OmegaConf.load(configs_dir / "reward" / "intrinsic.yaml")
    task = OmegaConf.load(configs_dir / "task" / "crafter.yaml")

    for hydra_only in ("defaults", "hydra"):
        if hydra_only in default:
            del default[hydra_only]
    # experiment.output_dir uses Hydra's ${now:} resolver; the cross-env path
    # supplies the output dir explicitly, so drop the interpolated field.
    if "experiment" in default and "output_dir" in default["experiment"]:
        del default["experiment"]["output_dir"]

    return OmegaConf.merge(default, {"agent": agent, "reward": reward, "task": task})
