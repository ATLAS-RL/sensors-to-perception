"""Tests for reset_full() on all intrinsic reward classes and CompositeReward."""

import numpy as np
import pytest

from exp2.rewards.composite import CompositeRewardFactory
from exp2.rewards.intrinsic import (
    ActionEntropyReward,
    CuriosityReward,
    DeathPenalty,
    ExplorationBonus,
    IntrinsicRewardManager,
    SkillCompletionBonus,
)

OBS_SHAPE = (63, 63, 3)
DUMMY_OBS = np.random.default_rng(42).random(OBS_SHAPE, dtype=np.float32)
DUMMY_INFO = {"inventory": {"collect_wood": 1}, "is_dead": False}


class TestCuriosityRewardResetFull:
    def test_reset_full_clears_state(self):
        reward = CuriosityReward(obs_shape=OBS_SHAPE, device="cpu")
        # Accumulate some state
        for _ in range(20):
            reward.compute(DUMMY_OBS, 0, DUMMY_OBS, {})
            reward.update(DUMMY_OBS, 0, DUMMY_OBS, {})

        assert reward._total_updates > 0
        assert len(reward._recent_rewards) > 0

        reward.reset_full()

        assert reward._total_updates == 0
        assert len(reward._recent_rewards) == 0
        assert len(reward._update_buffer) == 0
        # obs_rms should be fresh
        assert reward.obs_rms.count == pytest.approx(1e-8)
        assert reward.reward_rms.count == pytest.approx(1e-8)

    def test_reset_full_produces_working_module(self):
        """After reset_full(), compute/update should work normally."""
        reward = CuriosityReward(obs_shape=OBS_SHAPE, device="cpu")
        for _ in range(20):
            reward.compute(DUMMY_OBS, 0, DUMMY_OBS, {})
            reward.update(DUMMY_OBS, 0, DUMMY_OBS, {})

        reward.reset_full()

        # Should not raise
        val = reward.compute(DUMMY_OBS, 0, DUMMY_OBS, {})
        reward.update(DUMMY_OBS, 0, DUMMY_OBS, {})
        assert isinstance(val, float)


class TestExplorationBonusResetFull:
    def test_reset_full_clears_state(self):
        reward = ExplorationBonus()
        for _ in range(50):
            reward.compute(DUMMY_OBS, 0, DUMMY_OBS, {})
            reward.update(DUMMY_OBS, 0, DUMMY_OBS, {})

        assert len(reward._counts) > 0
        assert reward._total_visits > 0

        reward.reset_full()

        assert reward._projection is None
        assert len(reward._counts) == 0
        assert reward._total_visits == 0
        assert len(reward._recent_bonuses) == 0


class TestSkillCompletionBonusResetFull:
    def test_reset_full_clears_state(self):
        reward = SkillCompletionBonus()
        reward.compute(DUMMY_OBS, 0, DUMMY_OBS, DUMMY_INFO)
        reward.update(DUMMY_OBS, 0, DUMMY_OBS, DUMMY_INFO)

        reward.reset_full()

        assert len(reward._inventory_counts) == 0
        assert reward._total_bonus == 0.0
        assert len(reward._recent_bonuses) == 0


class TestDeathPenaltyResetFull:
    def test_reset_full_clears_state(self):
        reward = DeathPenalty()
        death_info = {"is_dead": True}
        for _ in range(5):
            reward.compute(DUMMY_OBS, 0, DUMMY_OBS, death_info)
            reward.update(DUMMY_OBS, 0, DUMMY_OBS, death_info)

        assert reward._death_count > 0
        assert reward._step_count > 0

        reward.reset_full()

        assert reward._step_count == 0
        assert reward._death_count == 0


class TestActionEntropyRewardResetFull:
    def test_reset_full_clears_state(self):
        reward = ActionEntropyReward()
        for i in range(20):
            reward.compute(DUMMY_OBS, i % 17, DUMMY_OBS, {})

        assert len(reward._action_history) > 0
        assert len(reward._recent_rewards) > 0

        reward.reset_full()

        assert len(reward._action_history) == 0
        assert len(reward._recent_rewards) == 0


class TestIntrinsicRewardManagerResetAllFull:
    def test_reset_all_full(self):
        manager = IntrinsicRewardManager(device="cpu")
        manager.add_reward("curiosity", CuriosityReward(obs_shape=OBS_SHAPE, device="cpu"))
        manager.add_reward("exploration", ExplorationBonus())
        manager.add_reward("death_penalty", DeathPenalty())

        # Accumulate state in all modules
        for _ in range(20):
            manager.compute_all(DUMMY_OBS, 0, DUMMY_OBS, {})
            manager.update_all(DUMMY_OBS, 0, DUMMY_OBS, {})

        manager.reset_all_full()

        curiosity = manager.rewards["curiosity"]
        exploration = manager.rewards["exploration"]
        death = manager.rewards["death_penalty"]

        assert curiosity._total_updates == 0
        assert exploration._total_visits == 0
        assert death._death_count == 0


class TestCompositeRewardResetFull:
    def test_reset_full_clears_all_state(self):
        factory = CompositeRewardFactory(
            obs_shape=OBS_SHAPE,
            num_actions=17,
            intrinsic_config={
                "curiosity": {"enabled": True},
                "exploration": {"enabled": True},
                "skill_completion": {"enabled": False},
                "death_penalty": {"enabled": False},
                "action_entropy": {"enabled": False},
            },
            device="cpu",
        )
        composite = factory.create()

        # Accumulate state
        for _ in range(20):
            composite.compute(DUMMY_OBS, 0, DUMMY_OBS, 1.0, {})
            composite.update(DUMMY_OBS, 0, DUMMY_OBS, {})

        assert len(composite._reward_history) > 0

        composite.reset_full()

        assert len(composite._reward_history) == 0
        assert len(composite._extrinsic_history) == 0
        assert len(composite._intrinsic_history) == 0
        assert composite._mean == 0.0
        assert composite._var == 1.0
        assert composite._count == pytest.approx(1e-8)

    def test_reset_full_allows_continued_use(self):
        """After reset_full(), compute should work normally."""
        factory = CompositeRewardFactory(
            obs_shape=OBS_SHAPE,
            num_actions=17,
            intrinsic_config={
                "curiosity": {"enabled": True},
                "exploration": {"enabled": True},
                "skill_completion": {"enabled": False},
                "death_penalty": {"enabled": False},
                "action_entropy": {"enabled": False},
            },
            device="cpu",
        )
        composite = factory.create()

        for _ in range(20):
            composite.compute(DUMMY_OBS, 0, DUMMY_OBS, 1.0, {})
            composite.update(DUMMY_OBS, 0, DUMMY_OBS, {})

        composite.reset_full()

        # Should not raise and should produce valid output
        info = composite.compute(DUMMY_OBS, 0, DUMMY_OBS, 1.0, {})
        assert hasattr(info, "total")
        assert isinstance(info.total, float)
