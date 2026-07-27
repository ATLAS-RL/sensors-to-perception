"""Experiment 2: GA Hyperparameter Sensitivity (12 configs x 5 seeds).

Iterates over GA hyperparameter variants, each differing from the defaults in
a single parameter, to identify which hyperparameters most affect GA performance.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
from atlas_commons import get_logger
from atlas_commons import seed_everything as set_all_seeds
from atlas_commons import setup_logging

from exp0.training.evaluator import FitnessEvaluator
from exp0.training.runner import ExperimentRunner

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
        training_episodes=training.get("episodes_per_eval", 50),
        eval_episodes=training.get("eval_episodes", 80),
        max_steps_per_episode=training.get("max_steps_per_episode", 500),
        device=experiment.get("device", "auto"),
    )


def build_ga_config(defaults, overrides):
    """Merge GA defaults with per-variant overrides into the nested config
    structure expected by create_evolution_engine."""
    merged = {**defaults, **overrides}
    return {
        "population": {
            "size": merged.get("population_size", 12),
            "elite_size": merged.get("elite_size", 2),
        },
        "evolution": {
            "generations": merged.get("generations", 30),
            "crossover_probability": merged.get("crossover_prob", 0.7),
            "mutation_probability": merged.get("mutation_prob", 0.3),
            "tournament_size": merged.get("tournament_size", 3),
        },
        "mutation": {
            "sigma": merged.get("mutation_sigma", 0.1),
        },
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Experiment 2: GA hyperparameter sensitivity")
    parser.add_argument("--ray", action="store_true", help="Use Ray for distributed execution")
    parser.add_argument("--gpus-per-task", type=float, default=1.0)
    parser.add_argument("--ray-address", type=str, default="auto")
    return parser.parse_args()


def main():
    setup_logging()
    args = parse_args()

    config_path = (
        Path(__file__).parent.parent / "configs" / "experiment" / "exp2_ga_hyperparams.yaml"
    )
    if not config_path.exists():
        logger.error("Config file not found", path=str(config_path))
        sys.exit(1)

    with open(config_path) as f:
        config = yaml.safe_load(f)

    exp_config = config["experiment"]
    seeds = exp_config["seeds"]
    output_dir = Path(exp_config["output_dir"])
    ga_defaults = config["ga_defaults"]
    variants = config["variants"]

    evaluator_factory = lambda seed: create_evaluator(seed, config)

    all_results = {}

    for variant_name, overrides in variants.items():
        logger.info("Running variant", variant=variant_name, overrides=overrides)

        variant_output_dir = output_dir / variant_name
        runner = ExperimentRunner(
            output_dir=variant_output_dir,
            seeds=seeds,
            verbose=True,
            use_ray=args.ray,
            num_gpus_per_task=args.gpus_per_task,
            ray_address=args.ray_address,
            use_wandb=config.get("logging", {}).get("use_wandb", True),
            wandb_project=config.get("logging", {}).get("wandb_project", "ga-reward-weights-exp"),
            wandb_tags=["exp2", variant_name],
        )

        ga_config = build_ga_config(ga_defaults, overrides)

        method_result = runner.run_ga(
            evaluator_factory=evaluator_factory,
            ga_config=ga_config,
        )
        all_results[variant_name] = method_result

    # Log summary
    logger.info("Experiment complete", experiment="exp2")
    for variant_name, method_result in all_results.items():
        logger.info(
            "Method result",
            method=variant_name,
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

    # Save aggregated results
    import json

    summary = {
        "experiment_name": exp_config["name"],
        "ga_defaults": ga_defaults,
        "variants": {
            name: {
                "overrides": variants[name],
                "mean_fitness": r.mean_fitness,
                "std_fitness": r.std_fitness,
                "seed_results": [
                    {"seed": sr.seed, "best_fitness": sr.best_fitness, "wall_time": sr.wall_time}
                    for sr in r.seed_results
                ],
            }
            for name, r in all_results.items()
        },
    }
    summary_path = output_dir / "experiment_results.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    logger.info("Results saved", path=str(summary_path))


if __name__ == "__main__":
    main()
