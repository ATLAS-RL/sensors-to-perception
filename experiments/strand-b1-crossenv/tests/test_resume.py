"""Resume / idempotence test: runner short-circuits on existing results.json."""

from __future__ import annotations

import json

from exp3.training.config import load_crossenv_config
from exp3.training.runner import ExperimentRunner

_SENTINEL_SUCCESS = 0.4242  # an implausible value a real run would not produce


def test_runner_short_circuits_on_existing_results(tmp_path):
    out_dir = tmp_path / "prescribed_t9_seed_0042"
    out_dir.mkdir(parents=True)

    cached = {
        "seed": 42,
        "eval_success_rate": _SENTINEL_SUCCESS,
        "eval_avg_reward": 1.23,
        "final_gaze_entropy": 0.0,
        "gaze_tile_visits": [0] * 64,
    }
    (out_dir / "results.json").write_text(json.dumps(cached))

    runner = ExperimentRunner(
        cfg=load_crossenv_config(),
        output_dir=str(out_dir),
        device="cpu",
        use_wandb=False,
        total_timesteps=10,
    )

    result = runner.run_condition(
        name="prescribed_t9",
        gaze_policy="learned",
        seeds=[42],
        experiment_name="resume",
        seed_output_dir=out_dir,
    )

    # If the runner had re-trained, eval_success_mean would not equal the
    # implausible cached sentinel.
    assert result["seed_results"][0]["eval_success_rate"] == _SENTINEL_SUCCESS
    assert result["eval_success_mean"] == _SENTINEL_SUCCESS
