"""Craftax evaluator — thin re-export of exp-0's FitnessEvaluator.

Kept as a named symbol here so Phase 1 dispatch configs reference `exp1.evaluation.craftax`
rather than reaching into exp-0 directly. Makes future substitution (e.g. alternative
training schedules) a one-file change.
"""

from __future__ import annotations

from exp0.training.evaluator import FitnessEvaluator as CraftaxEvaluator

__all__ = ["CraftaxEvaluator"]
