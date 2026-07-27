"""DesignSpace protocol — unified interface across the reward-weight and sensory-schedule spaces.

Each DesignSpace must expose:
  - sample(rng) -> np.ndarray     # draw one candidate in its native encoding
  - bounds() -> tuple[lo, hi]      # per-dimension bounds
  - decode(x) -> dict              # map an encoded vector to a named config
  - dimensionality: int            # property
"""

from typing import Protocol


class DesignSpace(Protocol):
    dimensionality: int

    def sample(self, rng): ...

    def bounds(self): ...

    def decode(self, x): ...
