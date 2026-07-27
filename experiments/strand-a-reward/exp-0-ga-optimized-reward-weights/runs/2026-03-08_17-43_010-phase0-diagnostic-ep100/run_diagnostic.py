"""Phase 0: Diagnostic Sweep — confirm longer training makes GA competitive.

Runs 3 methods (GA, Random Search, Extrinsic-only) for a single seed (42)
at a configurable training length. Agent hyperparameters (epsilon decay,
buffer size) are scaled proportionally with training length.

Usage:
    # Run locally
    uv run python scripts/run_diagnostic.py --episodes 100

    # Run on Ray cluster
    RAY_ADDRESS=192.168.1.240:6380 .venv/bin/ray job submit \
        --no-wait --working-dir . -- /path/to/.venv/bin/python \
        scripts/run_diagnostic.py --ray --gpus-per-task 0.5 --episodes 100
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.training.evaluator import FitnessEvaluator
from src.training.runner import ExperimentRunner
from src.utils.logging import get_logger, setup_logging
from src.utils.seed import set_all_seeds

logger = get_logger(__name__)

# Scale agent hyperparameters with training length
AGENT_OVERRIDES = {
    100: {"exploration": {"epsilon_decay_steps": 15000}, "learning": {"buffer_size": 30000}},
    200: {"exploration": {"epsilon_decay_steps": 25000}, "learning": {"buffer_size": 50000}},
    400: {"exploration": {"epsilon_decay_steps": 50000}, "learning": {"buffer_size": 100000}},
}


def create_evaluator(seed, episodes, agent_overrides):
    """Create a FitnessEvaluator with scaled agent hyperparameters."""
    set_all_seeds(seed)
    return FitnessEvaluator(
        variant="classic",
        agent_config=agent_overrides,
        reward_config={},
        training_episodes=episodes,
        eval_episodes=80,
        max_steps_per_episode=500,
        device="auto",
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Phase 0: Diagnostic sweep")
    parser.add_argument(
        "--episodes",
        type=int,
        default=100,
        choices=[100, 200, 400],
        help="Training episodes per evaluation (100/200/400)",
    )
    parser.add_argument("--ray", action="store_true", help="Use Ray for distributed execution")
    parser.add_argument("--gpus-per-task", type=float, default=1.0)
    parser.add_argument("--ray-address", type=str, default="auto")
    return parser.parse_args()


def main():
    setup_logging()
    args = parse_args()

    episodes = args.episodes
    agent_overrides = AGENT_OVERRIDES.get(episodes, AGENT_OVERRIDES[100])
    output_dir = Path(f"tmp/diagnostic/ep{episodes}")

    logger.info(
        "Diagnostic sweep",
        episodes=episodes,
        agent_overrides=agent_overrides,
        output_dir=str(output_dir),
    )

    # Build config dict for Ray evaluator factory compatibility
    config = {
        "agent": agent_overrides,
        "reward": {},
        "training": {
            "episodes_per_eval": episodes,
            "eval_episodes": 80,
            "max_steps_per_episode": 500,
        },
        "experiment": {"device": "auto"},
    }

    runner = ExperimentRunner(
        output_dir=output_dir,
        seeds=[42],
        verbose=True,
        use_ray=args.ray,
        num_gpus_per_task=args.gpus_per_task,
        ray_address=args.ray_address,
    )

    evaluator_factory = lambda seed: create_evaluator(seed, episodes, agent_overrides)

    # 3 methods: GA (92 evals), Random Search (92 evals), Extrinsic-only
    methods = {
        "ga": {
            "type": "ga",
            "ga_config": {
                "population": {"size": 12, "elite_size": 2},
                "evolution": {
                    "generations": 8,
                    "crossover_probability": 0.7,
                    "mutation_probability": 0.3,
                    "tournament_size": 3,
                },
                "mutation": {"sigma": 0.1},
            },
        },
        "random_search": {
            "type": "random_search",
            "n_evaluations": 92,
        },
        "extrinsic_only": {
            "type": "fixed",
            "config_name": "extrinsic_only",
        },
    }

    result = runner.run_experiment(
        experiment_name=f"diagnostic_ep{episodes}",
        methods=methods,
        evaluator_factory=evaluator_factory,
        config=config,
    )

    # Log summary
    logger.info("Diagnostic complete", episodes=episodes)
    for name, method_result in result.method_results.items():
        logger.info(
            "Method result",
            method=name,
            mean=f"{method_result.mean_fitness:.4f}",
            std=f"{method_result.std_fitness:.4f}",
        )
        for sr in method_result.seed_results:
            logger.info(
                "Seed result",
                seed=sr.seed,
                fitness=f"{sr.best_fitness:.4f}",
                wall_time=f"{sr.wall_time:.1f}s",
                n_evals=sr.n_evaluations,
            )

    result.save(output_dir / "experiment_results.json")
    logger.info("Results saved", path=str(output_dir / "experiment_results.json"))


if __name__ == "__main__":
    main()
