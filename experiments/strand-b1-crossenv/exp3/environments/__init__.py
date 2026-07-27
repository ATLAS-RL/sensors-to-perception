"""Environment wrappers for the Crafter cross-environment replication.

The cross-env trainer runs on Crafter via ``CrafterFoveatedEnv``, NOT on the
vendored Craftax/JAX wrapper. We therefore expose the Crafter adapter here and
deliberately do NOT eagerly import ``craftax_wrapper`` (which pulls in jax) so
``import src.environments`` stays JAX-free on the Mac dev / worker training
venvs. Import ``craftax_wrapper`` explicitly if the legacy Craftax path is ever
needed.
"""

from .crafter_foveated_env import (
    CRAFTER_ACHIEVEMENTS,
    CrafterFoveatedEnv,
    make_crafter_foveated_env,
)
from .crafter_wrapper import (
    CrafterEnvConfig,
    DummyCrafterEnv,
    FoveatedCrafterEnv,
    make_foveated_crafter,
)

__all__ = [
    "CRAFTER_ACHIEVEMENTS",
    "CrafterFoveatedEnv",
    "make_crafter_foveated_env",
    "CrafterEnvConfig",
    "DummyCrafterEnv",
    "FoveatedCrafterEnv",
    "make_foveated_crafter",
]
