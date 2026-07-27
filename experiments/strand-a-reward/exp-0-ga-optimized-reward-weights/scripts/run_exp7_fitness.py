"""Experiment 7: Fitness Function Ablation (5 fitness fns x 5 seeds).

Iterates over fitness function configurations (different weightings of
success_rate, efficiency, reward) to understand how the fitness function
design affects the quality of evolved reward weights.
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

from exp0.ga.evolution import (
    create_evolution_engine,
)
from exp0.training.evaluator import FitnessEvaluator
from exp0.training.runner import MethodResult, SeedResult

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


def build_ga_config_with_fitness(raw_ga_config, fitness_weights):
    """Build a nested GA config dict with custom fitness function weights."""
    return {
        "population": {
            "size": raw_ga_config.get("population_size", 12),
            "elite_size": raw_ga_config.get("elite_size", 2),
        },
        "evolution": {
            "generations": raw_ga_config.get("generations", 30),
            "crossover_probability": raw_ga_config.get("crossover_prob", 0.7),
            "mutation_probability": raw_ga_config.get("mutation_prob", 0.3),
            "tournament_size": raw_ga_config.get("tournament_size", 3),
        },
        "mutation": {
            "sigma": raw_ga_config.get("mutation_sigma", 0.1),
        },
        "fitness": {
            "success_rate_weight": fitness_weights.get("success_weight", 0.4),
            "efficiency_weight": fitness_weights.get("efficiency_weight", 0.3),
            "reward_weight": fitness_weights.get("reward_weight", 0.3),
        },
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Experiment 7: Fitness function ablation")
    parser.add_argument("--ray", action="store_true", help="Use Ray for distributed execution")
    parser.add_argument("--gpus-per-task", type=float, default=1.0)
    parser.add_argument("--ray-address", type=str, default="auto")
    return parser.parse_args()


def main():
    setup_logging()
    args = parse_args()

    config_path = (
        Path(__file__).parent.parent / "configs" / "experiment" / "exp7_fitness_ablation.yaml"
    )
    if not config_path.exists():
        logger.error("Config file not found", path=str(config_path))
        sys.exit(1)

    with open(config_path) as f:
        config = yaml.safe_load(f)

    exp_config = config["experiment"]
    seeds = exp_config["seeds"]
    output_dir = Path(exp_config["output_dir"])
    raw_ga_config = config["ga_config"]
    fitness_functions = config["fitness_functions"]
    generations = raw_ga_config.get("generations", 30)

    evaluator_factory = lambda seed: create_evaluator(seed, config)

    if args.ray:
        from exp0.training.ray_evaluator import create_ray_evaluator_factory

        evaluator_factory = create_ray_evaluator_factory(
            config=config,
            num_gpus_per_task=args.gpus_per_task,
            ray_address=args.ray_address,
        )

    all_results = {}

    for ff_name, ff_weights in fitness_functions.items():
        logger.info(
            "Running fitness function",
            name=ff_name,
            success_weight=ff_weights.get("success_weight", 0),
            efficiency_weight=ff_weights.get("efficiency_weight", 0),
            reward_weight=ff_weights.get("reward_weight", 0),
        )

        ga_config_nested = build_ga_config_with_fitness(raw_ga_config, ff_weights)

        seed_results = []
        for seed in seeds:
            variant_dir = output_dir / ff_name / f"seed_{seed:04d}"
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
                        generation_stats=cached.get("generation_stats"),
                        all_fitnesses=[float(x) for x in cached.get("all_fitnesses", [])],
                    )
                    seed_results.append(sr)
                    logger.info(
                        "Loaded cached result",
                        variant=ff_name,
                        seed=seed,
                        fitness=f"{sr.best_fitness:.4f}",
                    )
                    continue
                except (json.JSONDecodeError, KeyError):
                    pass

            set_all_seeds(seed)
            engine = create_evolution_engine(ga_config_nested)
            engine.initialize_population()

            evaluator = evaluator_factory(seed)

            all_fitnesses = []
            t_start = time.monotonic()

            for gen in range(generations):
                stats = engine.evolve_generation(evaluator)
                all_fitnesses.append(stats.best_fitness)
                if gen % 10 == 0 or gen == generations - 1:
                    logger.info(
                        "Generation complete",
                        variant=ff_name,
                        seed=seed,
                        gen=f"{gen + 1}/{generations}",
                        best=f"{stats.best_fitness:.4f}",
                        avg=f"{stats.avg_fitness:.4f}",
                    )

            wall_time = time.monotonic() - t_start

            best = engine.best_ever
            # Re-evaluate with the BALANCED fitness function to get a comparable score
            best_fr = evaluator(best)
            # Store both the variant-specific fitness and the balanced fitness
            variant_fitness = best_fr.compute_fitness(
                success_weight=ff_weights.get("success_weight", 0.4),
                efficiency_weight=ff_weights.get("efficiency_weight", 0.3),
                reward_weight=ff_weights.get("reward_weight", 0.3),
            )
            balanced_fitness = best_fr.compute_fitness(
                success_weight=0.4, efficiency_weight=0.3, reward_weight=0.3
            )

            pop_size = engine.population_size
            elite_size = engine.elite_size
            n_evaluations = pop_size + generations * (pop_size - elite_size)

            sr = SeedResult(
                seed=seed,
                method=ff_name,
                best_chromosome=best.to_dict(),
                best_fitness=balanced_fitness,
                best_fitness_result={
                    "success_rate": best_fr.success_rate,
                    "efficiency": best_fr.efficiency,
                    "average_reward": best_fr.average_reward,
                    "episodes_completed": best_fr.episodes_completed,
                    "total_steps": best_fr.total_steps,
                    "extra_metrics": {
                        **best_fr.extra_metrics,
                        "variant_fitness": variant_fitness,
                        "balanced_fitness": balanced_fitness,
                    },
                },
                wall_time=wall_time,
                n_evaluations=n_evaluations,
                generation_stats=[
                    {
                        "generation": s.generation,
                        "best_fitness": s.best_fitness,
                        "avg_fitness": s.avg_fitness,
                        "std_fitness": s.std_fitness,
                    }
                    for s in engine.history
                ],
                all_fitnesses=all_fitnesses,
            )

            variant_dir.mkdir(parents=True, exist_ok=True)
            with open(results_file, "w") as f:
                json.dump(asdict(sr), f, indent=2, default=str)

            seed_results.append(sr)
            logger.info(
                "Seed complete",
                variant=ff_name,
                seed=seed,
                balanced_fitness=f"{balanced_fitness:.4f}",
                variant_fitness=f"{variant_fitness:.4f}",
                wall_time=f"{wall_time:.1f}s",
            )

        all_results[ff_name] = MethodResult(method=ff_name, seed_results=seed_results)

    # Log summary
    logger.info("Experiment complete", experiment="exp7")
    for ff_name, method_result in all_results.items():
        logger.info(
            "Method result",
            method=ff_name,
            mean=f"{method_result.mean_fitness:.4f}",
            std=f"{method_result.std_fitness:.4f}",
        )

    # Save aggregated results
    summary = {
        "experiment_name": exp_config["name"],
        "fitness_functions": fitness_functions,
        "variants": {
            name: {
                "fitness_weights": fitness_functions[name],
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
