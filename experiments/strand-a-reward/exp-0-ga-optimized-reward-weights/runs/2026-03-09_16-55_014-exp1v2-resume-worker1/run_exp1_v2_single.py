"""Experiment 1 v2: Run a single (method, seed) pair.

Designed for parallel dispatch — each invocation handles one method+seed
combination. Resumable: skips if results already exist.

Usage:
    .venv/bin/python scripts/run_exp1_v2_single.py --method ga --seed 42
    .venv/bin/python scripts/run_exp1_v2_single.py --method random_search --seed 789
    .venv/bin/python scripts/run_exp1_v2_single.py --method bayesian_opt --seed 123
    .venv/bin/python scripts/run_exp1_v2_single.py --method hand_tuned --seed 42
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

VALID_METHODS = ["ga", "random_search", "bayesian_opt", "hand_tuned", "uniform", "extrinsic_only"]

# Method name to internal runner path name mapping
METHOD_TO_RUNNER_NAME = {
    "ga": "ga",
    "random_search": "random_search",
    "bayesian_opt": "bayesian_opt",
    "hand_tuned": "fixed_hand_tuned",
    "uniform": "fixed_uniform",
    "extrinsic_only": "fixed_extrinsic_only",
}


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
        training_episodes=training.get("episodes_per_eval", 100),
        eval_episodes=training.get("eval_episodes", 80),
        max_steps_per_episode=training.get("max_steps_per_episode", 500),
        device=experiment.get("device", "auto"),
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Run a single (method, seed) for exp1_v2")
    parser.add_argument("--method", required=True, choices=VALID_METHODS)
    parser.add_argument("--seed", required=True, type=int)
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

    # Use a local (non-SMB) output directory to avoid permission issues on CIFS mounts.
    # Results are copied to the shared tmp/ directory after completion.
    local_output = Path("/home/ivantha/projects/ga-optimized-reward-weights-exp/local_tmp/exp1_v2")
    shared_output = Path("tmp/exp1_v2")

    # Check if result already exists in shared output (resumability)
    runner_method_name = METHOD_TO_RUNNER_NAME[args.method]
    shared_result_path = shared_output / runner_method_name / f"seed_{args.seed:04d}" / "results.json"
    if shared_result_path.exists():
        logger.info("Result already exists in shared output, skipping", path=str(shared_result_path))
        return

    output_dir = local_output

    # Single seed
    runner = ExperimentRunner(
        output_dir=output_dir,
        seeds=[args.seed],
        verbose=True,
        use_wandb=True,
        wandb_project="ga-reward-weights-exp",
        wandb_notes=f"Exp1 v2: {args.method} seed={args.seed}",
        wandb_tags=["exp1_v2", args.method],
    )

    evaluator_factory = lambda seed: create_evaluator(seed, config)

    methods = config["methods"]

    # Convert GA config structure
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

    # Run only the requested method
    method_cfg = methods[args.method]
    method_type = method_cfg["type"]

    logger.info("Starting single run", method=args.method, seed=args.seed)

    if method_type == "ga":
        result = runner.run_ga(
            evaluator_factory=evaluator_factory,
            ga_config=method_cfg.get("ga_config", {}),
        )
    elif method_type == "random_search":
        result = runner.run_random_search(
            evaluator_factory=evaluator_factory,
            n_evaluations=method_cfg.get("n_evaluations", 92),
        )
    elif method_type == "bayesian_opt":
        result = runner.run_bayesian_opt(
            evaluator_factory=evaluator_factory,
            n_trials=method_cfg.get("n_trials", 92),
        )
    elif method_type == "fixed":
        result = runner.run_fixed_weights(
            evaluator_factory=evaluator_factory,
            config_name=method_cfg["config_name"],
        )

    sr = result.seed_results[0]
    logger.info(
        "Run complete",
        method=args.method,
        seed=args.seed,
        fitness=f"{sr.best_fitness:.4f}",
        wall_time=f"{sr.wall_time:.1f}s",
    )

    # Results saved locally at local_output. Pull to Mac after dispatch completes:
    #   scp -r ivantha-worker-1:/home/ivantha/projects/ga-optimized-reward-weights-exp/local_tmp/exp1_v2/ tmp/exp1_v2/
    local_result = local_output / runner_method_name / f"seed_{args.seed:04d}" / "results.json"
    logger.info("Result saved locally", path=str(local_result))


if __name__ == "__main__":
    main()
