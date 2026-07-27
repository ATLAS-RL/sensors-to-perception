"""Tests for the dummy environment interface (used in place of Craftax for testing)."""

import numpy as np

from exp0.environments.dummy_env import DummyEnv, make_dummy_env


class TestDummyEnvInterface:
    def test_observation_shape(self, dummy_env):
        """Observation shape matches Craftax-Classic (63x63x3 RGB)."""
        obs, info = dummy_env.reset()
        assert obs.shape == (63, 63, 3)
        assert obs.dtype == np.uint8

    def test_action_space(self, dummy_env):
        """Action space has 17 discrete actions."""
        assert dummy_env.action_space.n == 17

    def test_observation_space(self, dummy_env):
        """Observation space matches (63, 63, 3) uint8."""
        assert dummy_env.observation_space.shape == (63, 63, 3)
        assert dummy_env.observation_space.dtype == np.uint8

    def test_reset_returns_obs_and_info(self, dummy_env):
        """reset() returns a tuple of (observation, info)."""
        result = dummy_env.reset()
        assert len(result) == 2
        obs, info = result
        assert obs.shape == (63, 63, 3)
        assert isinstance(info, dict)

    def test_step_returns_five_values(self, dummy_env):
        """step() returns (obs, reward, terminated, truncated, info)."""
        dummy_env.reset()
        result = dummy_env.step(0)
        assert len(result) == 5
        obs, reward, terminated, truncated, info = result
        assert obs.shape == (63, 63, 3)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)

    def test_valid_action_range(self, dummy_env):
        """All actions in [0, 16] are valid."""
        dummy_env.reset()
        for action in range(17):
            obs, reward, terminated, truncated, info = dummy_env.step(action)
            if terminated or truncated:
                dummy_env.reset()


class TestDummyEnvEpisode:
    def test_episode_runs_to_completion(self):
        """An episode terminates within max_episode_steps."""
        env = make_dummy_env(max_episode_steps=100, seed=42)
        obs, info = env.reset()

        done = False
        steps = 0
        while not done:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            steps += 1

        assert steps <= 100
        assert steps > 0
        env.close()

    def test_multiple_episodes(self):
        """Running multiple consecutive episodes works correctly."""
        env = make_dummy_env(max_episode_steps=100, seed=42)
        for _ in range(3):
            obs, info = env.reset()
            done = False
            while not done:
                action = env.action_space.sample()
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
        env.close()

    def test_reward_range(self):
        """Rewards are in [-1, 1] range."""
        env = make_dummy_env(max_episode_steps=200, seed=42)
        obs, _ = env.reset()
        rewards = []
        for _ in range(50):
            obs, reward, terminated, truncated, info = env.step(0)
            rewards.append(reward)
            if terminated or truncated:
                obs, _ = env.reset()

        assert all(-1.0 <= r <= 1.0 for r in rewards)
        env.close()


class TestDummyEnvInfoKeys:
    def test_success_in_reset_info(self, dummy_env):
        """'success' key is present in info returned by reset()."""
        obs, info = dummy_env.reset()
        assert "success" in info
        assert info["success"] is False  # always False on reset

    def test_success_in_step_info(self, dummy_env):
        """'success' key is present in info returned by step()."""
        dummy_env.reset()
        obs, reward, terminated, truncated, info = dummy_env.step(0)
        assert "success" in info

    def test_success_is_bool(self):
        """The 'success' field in info is always a boolean."""
        env = make_dummy_env(max_episode_steps=100, seed=42)
        obs, info = env.reset()
        assert isinstance(info["success"], bool)

        done = False
        while not done:
            obs, reward, terminated, truncated, info = env.step(0)
            assert isinstance(info["success"], bool)
            done = terminated or truncated
        env.close()


class TestMakeDummyEnv:
    def test_factory_creates_env(self):
        """make_dummy_env returns a DummyEnv instance."""
        env = make_dummy_env()
        assert isinstance(env, DummyEnv)
        env.close()

    def test_factory_respects_max_steps(self):
        """make_dummy_env passes max_episode_steps correctly."""
        env = make_dummy_env(max_episode_steps=50, seed=0)
        assert env.max_episode_steps == 50
        env.close()

    def test_factory_seed_reproducibility(self):
        """Two envs with the same seed produce identical first observations."""
        env1 = make_dummy_env(max_episode_steps=100, seed=99)
        env2 = make_dummy_env(max_episode_steps=100, seed=99)
        obs1, _ = env1.reset()
        obs2, _ = env2.reset()
        np.testing.assert_array_equal(obs1, obs2)
        env1.close()
        env2.close()
