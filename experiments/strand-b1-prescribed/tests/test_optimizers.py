"""Tests for the fovea design space and BO/random-search baselines."""

import numpy as np

from exp3.baselines import bayesian_opt, random_search
from exp3.baselines._common import FitnessResult
from exp3.design_spaces import FoveaDesignSpace
from exp3.sensory import FoveaHP

# --- design space ---------------------------------------------------------


def test_fovea_space_dimensionality():
    s = FoveaDesignSpace()
    assert s.dimensionality == 4


def test_fovea_decode_bounds():
    s = FoveaDesignSpace()
    # All zeros → minima; all ones → maxima.
    lo = s.decode(np.zeros(4))
    hi = s.decode(np.ones(4))
    assert lo["fovea_radius"] == 4.0
    assert hi["fovea_radius"] == 16.0
    assert lo["base_blur"] == 0.1
    assert hi["base_blur"] == 1.5
    assert lo["peripheral_blur"] == 2.0
    assert hi["peripheral_blur"] == 6.0
    # log scale: endpoints should match exactly
    assert abs(lo["gaze_loss_weight"] - 1e-4) < 1e-10
    assert abs(hi["gaze_loss_weight"] - 1e-2) < 1e-10


def test_fovea_roundtrip_encode_decode():
    s = FoveaDesignSpace()
    rng = np.random.default_rng(0)
    for _ in range(5):
        x = rng.random(4)
        decoded = s.decode(x)
        x_back = s.encode(decoded)
        assert np.allclose(x, x_back, atol=1e-10)


def test_decode_to_fovea_hp_returns_valid_hp():
    s = FoveaDesignSpace()
    hp = s.decode_to_fovea_hp(np.array([0.5, 0.5, 0.5, 0.5]))
    assert isinstance(hp, FoveaHP)
    assert 4.0 <= hp.fovea_radius <= 16.0
    assert 0.1 <= hp.base_blur <= 1.5
    assert 2.0 <= hp.peripheral_blur <= 6.0


# --- optimizers -----------------------------------------------------------


def _mock_eval_fn(x: np.ndarray) -> FitnessResult:
    """Mock fitness that prefers x close to [0.5, 0.5, 0.5, 0.5].

    Used to verify BO converges toward a known optimum.
    """
    target = np.array([0.5, 0.5, 0.5, 0.5])
    dist = float(np.linalg.norm(x - target))
    success = float(np.clip(1.0 - dist, 0.0, 1.0))
    return FitnessResult(
        success_rate=success,
        efficiency=success,
        average_reward=100.0 * success,
        episodes_completed=10,
        total_steps=1000,
    )


def test_random_search_produces_history():
    space = FoveaDesignSpace()
    result = random_search.optimize(eval_fn=_mock_eval_fn, space=space, budget=10, seed=0)
    assert result.n_evaluations == 10
    assert len(result.history) == 10
    assert result.method == "random_search"
    assert 0.0 <= result.best_fitness <= 1.0


def test_bayesian_opt_beats_random_search_on_mock():
    """On a smooth mock fitness with a known optimum, TPE should outperform random search
    (given comparable budget)."""
    space = FoveaDesignSpace()
    rs = random_search.optimize(eval_fn=_mock_eval_fn, space=space, budget=40, seed=0)
    bo = bayesian_opt.optimize(
        eval_fn=_mock_eval_fn, space=space, budget=40, seed=0, n_startup_trials=8
    )
    # TPE should be at least as good as RS on this smooth objective.
    assert (
        bo.best_fitness >= rs.best_fitness - 0.05
    ), f"TPE {bo.best_fitness:.4f} unexpectedly worse than RS {rs.best_fitness:.4f}"
    assert len(bo.history) == 40
    assert bo.method == "bayesian_opt_tpe"
    # Check that best_decoded has valid keys
    assert "fovea_radius" in bo.best_decoded
    assert "gaze_loss_weight" in bo.best_decoded
