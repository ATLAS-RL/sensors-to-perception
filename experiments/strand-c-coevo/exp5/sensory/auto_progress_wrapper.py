"""Auto-advancing developmental observation wrapper.

Extends exp-2's DevelopmentalObservationWrapper to update `set_progress(p)`
automatically as the env is stepped, so the existing exp-0 training loop can
be reused unchanged for coevolution experiments.

Progress advances linearly from 0.0 to 1.0 across `total_training_steps`, then
saturates at 1.0 during evaluation — matching exp-2's `progress_mode="linear"`
semantics where progress is global_step / total_timesteps.
"""

from __future__ import annotations

from typing import Any, Tuple

from .schedule import SensorySchedule
from .wrapper import DevelopmentalObservationWrapper


class AutoProgressDevelopmentalWrapper(DevelopmentalObservationWrapper):
    """Wraps DevelopmentalObservationWrapper with automatic progress advancement.

    Usage:
        env = make_craftax_env(...)
        env = AutoProgressDevelopmentalWrapper(env, schedule, total_training_steps)
        # Use env as normal; progress updates automatically at each env.step().
    """

    def __init__(
        self,
        env,
        schedule: SensorySchedule,
        total_training_steps: int,
        mode: str = "linear",
    ):
        super().__init__(env, schedule)
        self.total_training_steps = max(1, int(total_training_steps))
        if mode not in ("linear", "inverse", "fixed_1.0", "fixed_0.0"):
            raise ValueError(f"unknown progress mode: {mode}")
        self.mode = mode
        self._global_step = 0
        self._apply_progress()

    def _apply_progress(self) -> None:
        if self.mode == "linear":
            p = min(1.0, self._global_step / max(1, self.total_training_steps - 1))
        elif self.mode == "inverse":
            p = max(0.0, 1.0 - self._global_step / max(1, self.total_training_steps - 1))
        elif self.mode == "fixed_1.0":
            p = 1.0
        else:  # fixed_0.0
            p = 0.0
        self.set_progress(p)

    def step(self, action) -> Tuple[Any, Any, Any, Any, Any]:
        self._global_step += 1
        self._apply_progress()
        return super().step(action)

    def get_global_step(self) -> int:
        return self._global_step
