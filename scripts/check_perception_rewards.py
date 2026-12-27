"""Check B.1–B.3 reward construction and the separate A.1 fixed controls on CPU."""

import json
import subprocess
import sys
from importlib import import_module
from pathlib import Path
from statistics import mean
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
A = EXPERIMENTS / "strand-a-reward"
STUDIES = {
    "strand-b1-prescribed": "exp3",
    "strand-b1-crossenv": "exp3",
    "strand-b2-emergent": "exp4",
    "strand-b3-sensory": "exp2",
}
LABELS = (42, 123, 456, 789, 1234, 1337, 2345, 3456, 4567, 5678)
OFFSETS = {10000: "reevaluation.json", 20000: "reevaluation_b.json"}


def check_controls(data, baselines):
    for method, expected in (("extrinsic_only", 0.9775), ("hand_tuned", 0.53125)):
        rates = {offset: [] for offset in OFFSETS}
        for seed in LABELS:
            folder = data / method / f"seed_{seed:04d}"
            original = json.loads((folder / "results.json").read_text())
            assert original["method"] == method and original["seed"] == seed, folder
            assert original["best_chromosome"]["scaled_weights"] == baselines[method], folder
            for offset, name in OFFSETS.items():
                row = json.loads((folder / name).read_text())
                assert (row["method"], row["seed"], row["reeval_seed"]) == (
                    method,
                    seed,
                    seed + offset,
                ), folder
                rates[offset].append(row["reeval_success_rate"])
        paired = mean(mean(pair) for pair in zip(*rates.values(), strict=True))
        assert abs(paired - expected) < 1e-12, (method, paired)
        print(method, {k: mean(v) for k, v in rates.items()}, f"paired mean {paired:.3%}")


class RewardBuilt(Exception):
    """Stop before any environment step or learning."""


def check_factory(study, baseline):
    from hydra import compose, initialize_config_dir

    path = EXPERIMENTS / study
    sys.path.insert(0, str(path))
    # Dummy environments need no Craftax textures or shared texture cache.
    sys.modules["craftax"] = None
    trainer = import_module(f"{STUDIES[study]}.training.trainer")
    if study == "strand-b1-crossenv":
        from exp3.training.config import load_crossenv_config

        cfg = load_crossenv_config()
    else:
        with initialize_config_dir(version_base=None, config_dir=str(path / "configs")):
            cfg = compose(config_name="default")

    def verify(reward, label):
        weights = reward.weights.to_dict()
        rnd = reward.intrinsic_manager.rewards["curiosity"]
        assert weights == baseline, weights
        assert reward.normalize_total and reward.clip_range == (-10, 10)
        assert rnd.normalize and rnd.clip == 5
        # Isolate total scaling from the values of the individual bonuses.
        with patch.object(reward.intrinsic_manager, "compute_all", return_value={}):
            totals = [reward.compute(None, 0, None, 25.0, {}).total for _ in range(12)]
        assert totals[:11] == [10.0] * 11 and abs(totals[11]) < 0.01, totals
        print(label, weights, "total", reward.normalize_total, reward.clip_range, "RND", rnd.clip)

    args = ()
    if study == "strand-b3-sensory":
        from exp2.distillation.trainer import _create_composite_reward
        from exp2.sensory.conditions import full_perception

        verify(_create_composite_reward(cfg, (63, 63, 3), 17, "cpu"), study + "/distillation")
        args = full_perception()

    create = trainer.CompositeRewardFactory.create

    def capture(factory, *args, **kwargs):
        verify(create(factory, *args, **kwargs), study)
        raise RewardBuilt

    with patch.object(trainer, "DQNAgent"), patch.object(
        trainer.CompositeRewardFactory, "create", capture
    ):
        try:
            trainer.train_single_run(cfg, *args, seed=42, device="cpu", use_dummy_env=True)
        except RewardBuilt:
            return
        raise AssertionError(f"{study} did not build a reward")


if __name__ == "__main__":
    sys.path[:0] = [str(A / "exp-0-ga-optimized-reward-weights"), str(ROOT / "common/src")]
    from exp0.baselines.fixed_weights import FIXED_CONFIGS
    from exp0.rewards.composite import RewardWeights

    baseline = FIXED_CONFIGS["hand_tuned"]
    assert baseline == RewardWeights().to_dict() and baseline != FIXED_CONFIGS["ga_evolved"]
    if not __debug__:
        raise RuntimeError("Run without -O to enable the checks")
    if len(sys.argv) == 1:
        check_controls(A / "exp-1-cross-space-optimizer-comparison/tmp/phase1-full", FIXED_CONFIGS)
        # Craftax and Crafter both import as exp3. Give each study its own interpreter.
        for study in STUDIES:
            subprocess.run([sys.executable, "-B", __file__, study], check=True)
    else:
        check_factory(sys.argv[1], baseline)
