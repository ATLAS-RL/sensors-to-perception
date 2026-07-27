"""Experiment 5: Compute Budget Scaling (5 budgets x 3 methods x 5 seeds).

Iterates over compute budgets crossed with optimization methods to understand
how each method scales with increasing evaluation budget.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import json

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


def parse_args():
    parser = argparse.ArgumentParser(description="Experiment 5: Compute budget scaling")
    parser.add_argument("--ray", action="store_true", help="Use Ray for distributed execution")
    parser.add_argument("--gpus-per-task", type=float, default=1.0)
    parser.add_argument("--ray-address", type=str, default="auto")
    return parser.parse_args()


def main():
    setup_logging()
    args = parse_args()

    config_path = (
        Path(__file__).parent.parent / "configs" / "experiment" / "exp5_compute_scaling.yaml"
    )
    if not config_path.exists():
        logger.error("Config file not found", path=str(config_path))
        sys.exit(1)

    with open(config_path) as f:
        config = yaml.safe_load(f)

    exp_config = config["experiment"]
    seeds = exp_config["seeds"]
    output_dir = Path(exp_config["output_dir"])
    budgets = config["budgets"]
    method_types = config["methods"]

    evaluator_factory = lambda seed: create_evaluator(seed, config)

    if args.ray:
        from exp0.training.ray_evaluator import create_ray_evaluator_factory

        evaluator_factory = create_ray_evaluator_factory(
            config=config,
            num_gpus_per_task=args.gpus_per_task,
            ray_address=args.ray_address,
        )

    # results[budget_label][method_name] = MethodResult
    all_results = {}

    for budget_cfg in budgets:
        n_evals = budget_cfg["evaluations"]
        ga_cfg = budget_cfg.get("ga", {})
        budget_label = f"budget_{n_evals}"
        logger.info("Running budget", evaluations=n_evals)

        budget_results = {}

        for method_type in method_types:
            method_output_dir = output_dir / budget_label / method_type
            runner = ExperimentRunner(
                output_dir=method_output_dir,
                seeds=seeds,
                verbose=True,
                use_ray=args.ray,
                num_gpus_per_task=args.gpus_per_task,
                ray_address=args.ray_address,
                use_wandb=config.get("logging", {}).get("use_wandb", True),
                wandb_project=config.get("logging", {}).get(
                    "wandb_project", "ga-reward-weights-exp"
                ),
                wandb_tags=["exp5", budget_label, method_type],
            )

            if method_type == "ga":
                ga_config_nested = {
                    "population": {
                        "size": ga_cfg.get("population_size", 12),
                        "elite_size": ga_cfg.get("elite_size", 2),
                    },
                    "evolution": {
                        "generations": ga_cfg.get("generations", 8),
                        "crossover_probability": ga_cfg.get("crossover_prob", 0.7),
                        "mutation_probability": ga_cfg.get("mutation_prob", 0.3),
                        "tournament_size": ga_cfg.get("tournament_size", 3),
                    },
                    "mutation": {
                        "sigma": ga_cfg.get("mutation_sigma", 0.1),
                    },
                }
                method_result = runner.run_ga(
                    evaluator_factory=evaluator_factory,
                    ga_config=ga_config_nested,
                )

            elif method_type == "random_search":
                method_result = runner.run_random_search(
                    evaluator_factory=evaluator_factory,
                    n_evaluations=n_evals,
                )

            elif method_type == "bayesian_opt":
                method_result = runner.run_bayesian_opt(
                    evaluator_factory=evaluator_factory,
                    n_trials=n_evals,
                )

            else:
                logger.warning("Unknown method type, skipping", method=method_type)
                continue

            budget_results[method_type] = method_result
            logger.info(
                "Budget method complete",
                method=method_type,
                evaluations=n_evals,
                mean=f"{method_result.mean_fitness:.4f}",
                std=f"{method_result.std_fitness:.4f}",
            )

        all_results[budget_label] = budget_results

    # Log summary
    logger.info("Experiment complete", experiment="exp5")
    for budget_cfg in budgets:
        n_evals = budget_cfg["evaluations"]
        budget_label = f"budget_{n_evals}"
        for method_type, method_result in all_results[budget_label].items():
            logger.info(
                "Method result",
                method=method_type,
                budget=n_evals,
                mean=f"{method_result.mean_fitness:.4f}",
                std=f"{method_result.std_fitness:.4f}",
            )

    # Save aggregated results
    summary = {
        "experiment_name": exp_config["name"],
        "budgets": {},
    }
    for budget_cfg in budgets:
        n_evals = budget_cfg["evaluations"]
        budget_label = f"budget_{n_evals}"
        summary["budgets"][budget_label] = {
            "evaluations": n_evals,
            "methods": {
                method_type: {
                    "mean_fitness": r.mean_fitness,
                    "std_fitness": r.std_fitness,
                    "seed_results": [
                        {
                            "seed": sr.seed,
                            "best_fitness": sr.best_fitness,
                            "wall_time": sr.wall_time,
                        }
                        for sr in r.seed_results
                    ],
                }
                for method_type, r in all_results[budget_label].items()
            },
        }

    summary_path = output_dir / "experiment_results.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    logger.info("Results saved", path=str(summary_path))


if __name__ == "__main__":
    main()
