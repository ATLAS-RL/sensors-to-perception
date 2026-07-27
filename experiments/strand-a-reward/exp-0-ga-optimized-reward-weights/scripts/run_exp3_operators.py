"""Experiment 3: GA Operator Ablation (7 configs x 5 seeds).

Iterates over selection/crossover/mutation operator combinations to determine
which operators contribute most to GA performance.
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

from exp0.ga.evolution import EvolutionEngine
from exp0.ga.operators import CrossoverOperator, MutationOperator, SelectionOperator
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


def create_engine_with_operators(ga_defaults, variant_cfg, seed):
    """Create an EvolutionEngine with specific operator choices."""
    selection_method = variant_cfg.get("selection", "tournament")
    crossover_method = variant_cfg.get("crossover", "uniform")
    mutation_method = variant_cfg.get("mutation", "gaussian")

    engine = EvolutionEngine(
        population_size=ga_defaults.get("population_size", 12),
        elite_size=ga_defaults.get("elite_size", 2),
        crossover_prob=ga_defaults.get("crossover_prob", 0.7),
        mutation_prob=ga_defaults.get("mutation_prob", 0.3),
        tournament_size=ga_defaults.get("tournament_size", 3),
        mutation_sigma=ga_defaults.get("mutation_sigma", 0.1),
        seed=seed,
    )

    # Replace default operators with the specified ones
    engine.selection = SelectionOperator(
        method=selection_method,
        tournament_size=ga_defaults.get("tournament_size", 3),
        seed=seed,
    )
    engine.crossover = CrossoverOperator(method=crossover_method, seed=seed)

    is_adaptive = mutation_method == "adaptive"
    engine.mutation = MutationOperator(
        method="gaussian" if is_adaptive else mutation_method,
        sigma=ga_defaults.get("mutation_sigma", 0.1),
        adaptive=is_adaptive,
        seed=seed,
    )

    return engine


def parse_args():
    parser = argparse.ArgumentParser(description="Experiment 3: GA operator ablation")
    parser.add_argument("--ray", action="store_true", help="Use Ray for distributed execution")
    parser.add_argument("--gpus-per-task", type=float, default=1.0)
    parser.add_argument("--ray-address", type=str, default="auto")
    return parser.parse_args()


def main():
    setup_logging()
    args = parse_args()

    config_path = (
        Path(__file__).parent.parent / "configs" / "experiment" / "exp3_operator_ablation.yaml"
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
    generations = ga_defaults.get("generations", 30)

    evaluator_factory = lambda seed: create_evaluator(seed, config)

    if args.ray:
        from exp0.training.ray_evaluator import create_ray_evaluator_factory

        evaluator_factory = create_ray_evaluator_factory(
            config=config,
            num_gpus_per_task=args.gpus_per_task,
            ray_address=args.ray_address,
        )

    all_results = {}

    for variant_name, variant_cfg in variants.items():
        logger.info(
            "Running variant",
            variant=variant_name,
            selection=variant_cfg.get("selection"),
            crossover=variant_cfg.get("crossover"),
            mutation=variant_cfg.get("mutation"),
        )

        seed_results = []
        for seed in seeds:
            variant_dir = output_dir / variant_name / f"seed_{seed:04d}"
            results_file = variant_dir / "results.json"

            # Resumability: skip if already computed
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
                        seed=seed,
                        fitness=f"{sr.best_fitness:.4f}",
                    )
                    continue
                except (json.JSONDecodeError, KeyError) as exc:
                    logger.warning("Failed to load cache", seed=seed, error=str(exc))

            set_all_seeds(seed)
            engine = create_engine_with_operators(ga_defaults, variant_cfg, seed)
            engine.initialize_population()

            evaluator = evaluator_factory(seed)

            import time

            all_fitnesses = []
            t_start = time.monotonic()

            for gen in range(generations):
                stats = engine.evolve_generation(evaluator)
                all_fitnesses.append(stats.best_fitness)
                logger.info(
                    "Generation complete",
                    variant=variant_name,
                    seed=seed,
                    gen=f"{gen + 1}/{generations}",
                    best=f"{stats.best_fitness:.4f}",
                    avg=f"{stats.avg_fitness:.4f}",
                )

            wall_time = time.monotonic() - t_start

            best = engine.best_ever
            best_fitness_result = evaluator(best)
            best_fitness = best_fitness_result.compute_fitness()

            pop_size = engine.population_size
            elite_size = engine.elite_size
            n_evaluations = pop_size + generations * (pop_size - elite_size)

            from dataclasses import asdict

            sr = SeedResult(
                seed=seed,
                method=variant_name,
                best_chromosome=best.to_dict(),
                best_fitness=best_fitness,
                best_fitness_result={
                    "success_rate": best_fitness_result.success_rate,
                    "efficiency": best_fitness_result.efficiency,
                    "average_reward": best_fitness_result.average_reward,
                    "episodes_completed": best_fitness_result.episodes_completed,
                    "total_steps": best_fitness_result.total_steps,
                    "extra_metrics": best_fitness_result.extra_metrics,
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

            # Save individual seed result
            variant_dir.mkdir(parents=True, exist_ok=True)
            with open(results_file, "w") as f:
                json.dump(asdict(sr), f, indent=2, default=str)

            seed_results.append(sr)
            logger.info(
                "Seed complete",
                variant=variant_name,
                seed=seed,
                fitness=f"{best_fitness:.4f}",
                wall_time=f"{wall_time:.1f}s",
            )

        all_results[variant_name] = MethodResult(method=variant_name, seed_results=seed_results)

    # Log summary
    logger.info("Experiment complete", experiment="exp3")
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
    summary = {
        "experiment_name": exp_config["name"],
        "variants": {
            name: {
                "operators": variants[name],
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
