"""Experiment 1 v2: Main Comparison with corrected training length.

Re-runs the 6-method × 5-seed comparison with longer per-evaluation training
(200 episodes instead of 50) and scaled agent hyperparameters so intrinsic
rewards have time to shape behavior.

Results saved to tmp/exp1_v2/ (preserves original exp1 results).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml

from src.training.evaluator import FitnessEvaluator
from src.training.runner import ExperimentRunner
from src.utils.logging import get_logger, setup_logging
from src.utils.seed import set_all_seeds

logger = get_logger(__name__)


def create_evaluator(seed, config):
    """Create a FitnessEvaluator for a given seed."""
    set_all_seeds(seed)
    training = config.get("training", {})
    experiment = config.get("experiment", {})
    return FitnessEvaluator(
        variant=config.get("variant", "classic"),
        image_size=tuple(config["image_size"]) if config.get("image_size") else None,
        agent_config=config.get("agent", {}),
        reward_config=config.get("reward", {}),
        training_episodes=training.get("episodes_per_eval", 200),
        eval_episodes=training.get("eval_episodes", 80),
        max_steps_per_episode=training.get("max_steps_per_episode", 500),
        device=experiment.get("device", "auto"),
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Experiment 1 v2: GA vs baselines with corrected training length"
    )
    parser.add_argument("--ray", action="store_true", help="Use Ray for distributed execution")
    parser.add_argument("--gpus-per-task", type=float, default=1.0)
    parser.add_argument("--ray-address", type=str, default="auto")
    parser.add_argument("--node-ip", type=str, default=None, help="Pin all tasks to this worker IP")
    return parser.parse_args()


def main():
    setup_logging()
    args = parse_args()

    config_path = Path(__file__).parent.parent / "configs" / "experiment" / "exp1_v2.yaml"
    if not config_path.exists():
        logger.error("Config file not found", path=str(config_path))
        sys.exit(1)

    with open(config_path) as f:
        config = yaml.safe_load(f)

    exp_config = config["experiment"]
    seeds = exp_config["seeds"]
    output_dir = Path(exp_config["output_dir"])

    runner = ExperimentRunner(
        output_dir=output_dir,
        seeds=seeds,
        verbose=True,
        use_ray=args.ray,
        num_gpus_per_task=args.gpus_per_task,
        ray_address=args.ray_address,
        node_ip=args.node_ip,
    )

    evaluator_factory = lambda seed: create_evaluator(seed, config)

    methods = config["methods"]

    # Convert YAML ga_config keys to the nested structure expected by create_evolution_engine
    for name, method_cfg in methods.items():
        if method_cfg.get("type") == "ga" and "ga_config" in method_cfg:
            raw = method_cfg["ga_config"]
            method_cfg["ga_config"] = {
                "population": {
                    "size": raw.get("population_size", 12),
                    "elite_size": raw.get("elite_size", 2),
                },
                "evolution": {
                    "generations": raw.get("generations", 8),
                    "crossover_probability": raw.get("crossover_prob", 0.7),
                    "mutation_probability": raw.get("mutation_prob", 0.3),
                    "tournament_size": raw.get("tournament_size", 3),
                },
                "mutation": {
                    "sigma": raw.get("mutation_sigma", 0.1),
                },
            }

    result = runner.run_experiment(
        experiment_name=exp_config["name"],
        methods=methods,
        evaluator_factory=evaluator_factory,
        config=config,
    )

    # Log summary
    logger.info("Experiment complete", experiment="exp1_v2")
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
            )

    result.save(output_dir / "experiment_results.json")
    logger.info("Results saved", path=str(output_dir / "experiment_results.json"))


if __name__ == "__main__":
    main()
