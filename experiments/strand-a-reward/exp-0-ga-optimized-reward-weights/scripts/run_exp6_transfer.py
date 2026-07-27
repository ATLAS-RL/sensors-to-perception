"""Experiment 6: Training Length Transfer (3 weights x 3 lengths x 5 seeds).

Evaluates weight configurations discovered at one training length across
different training lengths, testing whether GA-evolved weights generalize.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import time
from dataclasses import asdict

import yaml
from atlas_commons import get_logger
from atlas_commons import seed_everything as set_all_seeds
from atlas_commons import setup_logging

from exp0.baselines.fixed_weights import get_fixed_chromosome
from exp0.ga.chromosome import RewardWeightChromosome
from exp0.training.evaluator import FitnessEvaluator
from exp0.training.runner import MethodResult, SeedResult

logger = get_logger(__name__)


def create_evaluator_with_episodes(seed, config, training_episodes, eval_episodes=100):
    """Create a FitnessEvaluator with a specific training episode count."""
    set_all_seeds(seed)
    experiment = config.get("experiment", {})
    return FitnessEvaluator(
        variant=config.get("variant", "classic"),
        image_size=tuple(config["image_size"]) if config.get("image_size") else None,
        agent_config=config.get("agent", {}),
        reward_config=config.get("reward", {}),
        training_episodes=training_episodes,
        eval_episodes=eval_episodes,
        max_steps_per_episode=config.get("max_steps_per_episode", 500),
        device=experiment.get("device", "auto"),
    )


def load_chromosome_from_exp1(source_name, exp1_dir):
    """Load the best chromosome from Experiment 1 results for a given method.

    Falls back to the fixed 'ga_evolved' or 'hand_tuned' config from
    fixed_weights if the Experiment 1 results are not available.
    """
    results_file = exp1_dir / "experiment_results.json"
    if results_file.exists():
        try:
            with open(results_file) as f:
                data = json.load(f)
            methods = data.get("methods", {})
            if source_name in methods:
                seed_results = methods[source_name].get("seed_results", [])
                if seed_results:
                    # Pick the seed result with the highest fitness
                    best_sr = max(seed_results, key=lambda sr: sr["best_fitness"])
                    return RewardWeightChromosome.from_dict(best_sr["best_chromosome"])
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            logger.warning("Failed to load exp1 result", source=source_name, error=str(exc))

    # Fallback to known fixed configs
    fallback_map = {
        "ga_evolved": "ga_evolved",
        "random_best": "hand_tuned",  # best available fallback
    }
    fallback_name = fallback_map.get(source_name, "hand_tuned")
    logger.info("Using fallback fixed config", fallback=fallback_name, source=source_name)
    return get_fixed_chromosome(fallback_name)


def parse_args():
    parser = argparse.ArgumentParser(description="Experiment 6: Training length transfer")
    parser.add_argument("--ray", action="store_true", help="Use Ray for distributed execution")
    parser.add_argument("--gpus-per-task", type=float, default=1.0)
    parser.add_argument("--ray-address", type=str, default="auto")
    return parser.parse_args()


def main():
    setup_logging()
    parse_args()

    config_path = Path(__file__).parent.parent / "configs" / "experiment" / "exp6_transfer.yaml"
    if not config_path.exists():
        logger.error("Config file not found", path=str(config_path))
        sys.exit(1)

    with open(config_path) as f:
        config = yaml.safe_load(f)

    exp_config = config["experiment"]
    seeds = exp_config["seeds"]
    output_dir = Path(exp_config["output_dir"])
    weight_sources = config["weight_sources"]
    training_lengths = config["training_lengths"]
    eval_episodes = config.get("evaluation", {}).get("episodes", 100)

    # Resolve the experiment 1 results directory (sibling of this experiment)
    exp1_dir = Path("tmp/exp1")

    # Load chromosomes for each weight source
    chromosomes = {}
    for source in weight_sources:
        name = source["name"]
        source_type = source["type"]
        if source_type == "fixed":
            chromosomes[name] = get_fixed_chromosome(name)
        elif source_type == "from_exp1":
            # Map source names to exp1 method keys
            exp1_method_map = {
                "ga_evolved": "ga",
                "random_best": "random_search",
            }
            exp1_key = exp1_method_map.get(name, name)
            chromosomes[name] = load_chromosome_from_exp1(exp1_key, exp1_dir)
        else:
            logger.warning("Unknown source type, skipping", source_type=source_type, name=name)
            continue

        logger.info(
            "Loaded chromosome",
            name=name,
            weights=chromosomes[name].get_scaled_weights(),
        )

    # results[weight_source][training_label] = MethodResult
    all_results = {}

    for source in weight_sources:
        source_name = source["name"]
        if source_name not in chromosomes:
            continue

        chromosome = chromosomes[source_name]
        all_results[source_name] = {}

        for length_cfg in training_lengths:
            training_episodes = length_cfg["episodes"]
            label = length_cfg["label"]
            variant_name = f"{source_name}_{label}"

            logger.info(
                "Running transfer variant",
                source=source_name,
                length=label,
                episodes=training_episodes,
            )

            seed_results = []
            for seed in seeds:
                variant_dir = output_dir / variant_name / f"seed_{seed:04d}"
                results_file = variant_dir / "results.json"

                # Resumability
                if results_file.exists():
                    try:
                        with open(results_file) as f:
                            cached = json.load(f)
                        sr = SeedResult(
                            seed=cached["seed"],
                            method=cached["method"],
                            best_chromosome=cached["best_chromosome"],
                            best_fitness=float(cached["best_fitness"]),
                            best_fitness_result=cached["best_fitness_result"],
                            wall_time=float(cached["wall_time"]),
                            n_evaluations=int(cached["n_evaluations"]),
                        )
                        seed_results.append(sr)
                        logger.info(
                            "Loaded cached result",
                            variant=variant_name,
                            seed=seed,
                            fitness=f"{sr.best_fitness:.4f}",
                        )
                        continue
                    except (json.JSONDecodeError, KeyError):
                        pass

                set_all_seeds(seed)
                evaluator = create_evaluator_with_episodes(
                    seed, config, training_episodes, eval_episodes
                )

                t_start = time.monotonic()
                fitness_result = evaluator(chromosome)
                wall_time = time.monotonic() - t_start
                fitness = fitness_result.compute_fitness()

                sr = SeedResult(
                    seed=seed,
                    method=variant_name,
                    best_chromosome=chromosome.to_dict(),
                    best_fitness=fitness,
                    best_fitness_result={
                        "success_rate": fitness_result.success_rate,
                        "efficiency": fitness_result.efficiency,
                        "average_reward": fitness_result.average_reward,
                        "episodes_completed": fitness_result.episodes_completed,
                        "total_steps": fitness_result.total_steps,
                        "extra_metrics": fitness_result.extra_metrics,
                    },
                    wall_time=wall_time,
                    n_evaluations=1,
                )

                variant_dir.mkdir(parents=True, exist_ok=True)
                with open(results_file, "w") as f:
                    json.dump(asdict(sr), f, indent=2, default=str)

                seed_results.append(sr)
                logger.info(
                    "Seed complete",
                    variant=variant_name,
                    seed=seed,
                    fitness=f"{fitness:.4f}",
                    wall_time=f"{wall_time:.1f}s",
                )

            all_results[source_name][label] = MethodResult(
                method=variant_name, seed_results=seed_results
            )

    # Log summary
    logger.info("Experiment complete", experiment="exp6")
    for source_name, length_results in all_results.items():
        for label, method_result in length_results.items():
            logger.info(
                "Method result",
                method=source_name,
                length=label,
                mean=f"{method_result.mean_fitness:.4f}",
                std=f"{method_result.std_fitness:.4f}",
            )

    # Save aggregated results
    summary = {
        "experiment_name": exp_config["name"],
        "weight_sources": {
            source_name: {
                label: {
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
                for label, r in length_results.items()
            }
            for source_name, length_results in all_results.items()
        },
    }
    summary_path = output_dir / "experiment_results.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    logger.info("Results saved", path=str(summary_path))


if __name__ == "__main__":
    main()
