"""Probe the released A/C drivers through reward construction and one replay write."""

import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "experiments/strand-a-reward"
SEARCH = A / "exp-1-cross-space-optimizer-comparison"
JOINT = ROOT / "experiments/strand-c-coevo"
# Use the released trainer, never the separate exp0 copy in thread-t-reeval.
sys.path[:0] = [
    str(A / "exp-0-ga-optimized-reward-weights"),
    str(SEARCH),
    str(JOINT),
    str(ROOT / "common/src"),
]

from exp0.training import trainer  # noqa: E402
from exp5.baselines._fixed_points import extrinsic_only_joint_x  # noqa: E402


class OneStep(gym.Env):
    observation_space = gym.spaces.Box(0, 1, (63, 63, 3), dtype=np.float32)
    action_space = gym.spaces.Discrete(17)
    frame = np.zeros(observation_space.shape, dtype=np.float32)

    def reset(self, **kwargs):
        return self.frame, {}

    def step(self, action):
        return self.frame, 25.0, True, False, {}


class SetupComplete(Exception):
    """Stop the driver after the real trainer has built its reward object."""


class RewardPaths(unittest.TestCase):
    def probe(self, invoke, weight):
        with (
            patch("exp0.training.evaluator.make_craftax_env", return_value=OneStep()),
            patch("exp1.evaluation.sensory.make_craftax_env", return_value=OneStep()),
            patch("exp5.evaluation.joint.make_craftax_env", return_value=OneStep()),
            patch.object(trainer, "DQNAgent") as agent,
            patch.object(
                trainer.Trainer, "train", autospec=True, side_effect=SetupComplete
            ) as stop,
            self.assertRaises(SetupComplete),
        ):
            invoke()

        instance = stop.call_args.args[0]
        reward = instance.composite_reward
        self.assertEqual(instance.reward_config, {})
        self.assertFalse(reward.normalize_total)
        self.assertIsNone(reward.clip_range)
        self.assertEqual(list(reward.weights.to_dict().values()), [weight, 0, 0, 0, 0])
        modules = reward.intrinsic_manager.rewards
        self.assertEqual(
            set(modules),
            {"curiosity", "exploration", "skill_completion", "death_penalty", "action_entropy"},
        )
        rnd = modules["curiosity"]
        self.assertTrue(rnd.normalize)
        self.assertEqual(rnd.clip, 5)
        # Fix the prediction error at 100. Simulate the first update with unit
        # reference variance so the test needs no optimiser step or learned model.
        with (
            patch.object(rnd.target_network, "forward", return_value=torch.zeros(1, 128)),
            patch.object(rnd.predictor_network, "forward", return_value=torch.full((1, 128), 10.0)),
        ):
            frame = OneStep.frame
            first = reward.compute(frame, 0, frame, 25, {})
            self.assertEqual(first.intrinsic_breakdown["curiosity"], 100)
            self.assertEqual(first.total, 25 + weight * 100)
            rnd._total_updates = 1
            # Shift the running mean to test both tails and an interior value.
            for mean, expected in [(110, -5), (97, 3)] + [(0, 5)] * 8:
                rnd.reward_rms.mean = np.array(float(mean))
                result = reward.compute(frame, 0, frame, 25, {})
                self.assertAlmostEqual(result.intrinsic_breakdown["curiosity"], expected)
                self.assertAlmostEqual(result.total, 25 + weight * expected)
            # Entry 12 crosses the optional total-standardisation threshold.
            agent.return_value.select_action.return_value = 0
            instance.run_episode(training=False)
            stored = agent.return_value.store_transition.call_args.args[2]
            self.assertEqual(stored, 25 + weight * 5)

    def driver(self, root, script, payload, weight):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidate.json"
            path.write_text(json.dumps(payload))
            flag = "--x-json" if script == "run_fixed_x" else "--results-json"
            argv = [script, flag, str(path), "--device", "cpu"]
            if script == "run_fixed_x":
                argv.extend(["--seed", "42", "--output-dir", directory])
            # Fixed substitutions write campaign metadata even when logging is disabled.
            with patch.object(sys, "argv", argv), patch("atlas_commons.runtime.init_wandb_run"):
                self.probe(runpy.run_path(str(root / "scripts" / f"{script}.py"))["main"], weight)

    # The wrapper supports import without JAX. Avoid building or reading game
    # texture caches at import time for an entirely synthetic environment.
    @patch.dict(sys.modules, {"jax": None})
    def test_search_and_reassessment(self):
        for space, size in [("reward_weights", 5), ("sensory_schedules", 13), ("joint", 18)]:
            root = JOINT if space == "joint" else SEARCH
            search = runpy.run_path(str(root / "scripts/run_phase0_single.py"))
            design = search["_make_space"](space)
            kwargs = dict(
                seed=42, training_episodes=50, eval_episodes=80, max_steps=500, device="cpu"
            )
            payload = dict(method="ga", seed=42, space=space)
            genes = np.zeros(size)
            genes[0] = 1.0  # Maximum curiosity for A.1/C, a blur setting for A.2.
            if root == JOINT:
                evaluator, _ = search["_make_evaluator"]("craftax", design, **kwargs)
                candidate = genes
                baseline = extrinsic_only_joint_x(design)
                payload.update(best_x=candidate.tolist(), label="fixture")
            else:
                evaluator, _ = search["_make_evaluator"](
                    "craftax", space, dimensionality=size, **kwargs
                )
                candidate = design.decode(genes)
                baseline = design.fixed_chromosome("extrinsic_only")
                payload.update(best_chromosome=candidate.to_dict())
            weight = 0 if space == "sensory_schedules" else 2
            with self.subTest(space=space, path="search"):
                self.probe(lambda: evaluator(candidate), weight)
            with self.subTest(space=space, path="extrinsic_only"):
                self.probe(lambda: evaluator(baseline), 0)
            with self.subTest(space=space, path="reassessment"):
                self.driver(root, "reevaluate_single", payload, weight)
            if root == JOINT:
                with self.subTest(space=space, path="substitution"):
                    self.driver(root, "run_fixed_x", payload, weight)


if __name__ == "__main__":
    unittest.main()
