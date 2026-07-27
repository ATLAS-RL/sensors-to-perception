"""Experiment 4: Gene Sensitivity Analysis (15 configs x 5 seeds).

Runs single-gene and gene-pair optimization to measure the individual and
pairwise contribution of each reward weight gene.  Genes not being optimized
are frozen at their hand-tuned base values.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import time
from copy import deepcopy

import yaml
from atlas_commons import get_logger
from atlas_commons import seed_everything as set_all_seeds
from atlas_commons import setup_logging

from exp0.ga.chromosome import DEFAULT_GENE_CONFIGS
from exp0.ga.evolution import create_evolution_engine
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


def make_masked_evaluator(base_evaluator, active_genes, base_weights, all_gene_configs):
    """Wrap an evaluator so that non-active genes are clamped to base_weights.

    The GA optimizes only the *active_genes*; all other genes are fixed at the
    hand-tuned baseline values before calling the real evaluator.
    """

    def masked_eval(chromosome):
        # Create a new chromosome with base weights for frozen genes
        patched = chromosome.copy()
        for cfg in all_gene_configs:
            if cfg.name not in active_genes:
                patched.set_gene_value(cfg.name, base_weights[cfg.name], scaled=True)
        return base_evaluator(patched)

    return masked_eval


def build_ga_config(raw_config):
    """Convert flat YAML GA config to the nested structure expected by
    create_evolution_engine."""
    return {
        "population": {
            "size": raw_config.get("population_size", 12),
            "elite_size": raw_config.get("elite_size", 2),
        },
        "evolution": {
            "generations": raw_config.get("generations", 15),
            "crossover_probability": raw_config.get("crossover_prob", 0.7),
            "mutation_probability": raw_config.get("mutation_prob", 0.3),
            "tournament_size": raw_config.get("tournament_size", 3),
        },
        "mutation": {
            "sigma": raw_config.get("mutation_sigma", 0.1),
        },
    }


def run_sensitivity_variant(
    variant_name,
    active_genes,
    ga_config_nested,
    seeds,
    evaluator_factory,
    base_weights,
    output_dir,
    config,
):
    """Run a single sensitivity variant across all seeds."""
    all_gene_configs = deepcopy(DEFAULT_GENE_CONFIGS)
    generations = ga_config_nested.get("evolution", {}).get("generations", 15)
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
                    generation_stats=cached.get("generation_stats"),
                    all_fitnesses=[float(x) for x in cached.get("all_fitnesses", [])],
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
        engine = create_evolution_engine(ga_config_nested)
        engine.initialize_population()

        base_eval = evaluator_factory(seed)
        masked_eval = make_masked_evaluator(base_eval, active_genes, base_weights, all_gene_configs)

        all_fitnesses = []
        t_start = time.monotonic()

        for gen in range(generations):
            stats = engine.evolve_generation(masked_eval)
            all_fitnesses.append(stats.best_fitness)
            if gen % 5 == 0 or gen == generations - 1:
                logger.info(
                    "Generation complete",
                    variant=variant_name,
                    seed=seed,
                    gen=f"{gen + 1}/{generations}",
                    best=f"{stats.best_fitness:.4f}",
                )

        wall_time = time.monotonic() - t_start
        best = engine.best_ever
        best_fr = masked_eval(best)
        best_fitness = best_fr.compute_fitness()

        pop_size = engine.population_size
        elite_size = engine.elite_size
        n_evaluations = pop_size + generations * (pop_size - elite_size)

        sr = SeedResult(
            seed=seed,
            method=variant_name,
            best_chromosome=best.to_dict(),
            best_fitness=best_fitness,
            best_fitness_result={
                "success_rate": best_fr.success_rate,
                "efficiency": best_fr.efficiency,
                "average_reward": best_fr.average_reward,
                "episodes_completed": best_fr.episodes_completed,
                "total_steps": best_fr.total_steps,
                "extra_metrics": best_fr.extra_metrics,
            },
            wall_time=wall_time,
            n_evaluations=n_evaluations,
            all_fitnesses=all_fitnesses,
        )

        from dataclasses import asdict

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

    return MethodResult(method=variant_name, seed_results=seed_results)


def parse_args():
    parser = argparse.ArgumentParser(description="Experiment 4: Gene sensitivity analysis")
    parser.add_argument("--ray", action="store_true", help="Use Ray for distributed execution")
    parser.add_argument("--gpus-per-task", type=float, default=1.0)
    parser.add_argument("--ray-address", type=str, default="auto")
    return parser.parse_args()


def main():
    setup_logging()
    args = parse_args()

    config_path = (
        Path(__file__).parent.parent / "configs" / "experiment" / "exp4_gene_sensitivity.yaml"
    )
    if not config_path.exists():
        logger.error("Config file not found", path=str(config_path))
        sys.exit(1)

    with open(config_path) as f:
        config = yaml.safe_load(f)

    exp_config = config["experiment"]
    seeds = exp_config["seeds"]
    output_dir = Path(exp_config["output_dir"])
    base_weights = config["base_weights"]
    ga_config_nested = build_ga_config(config["ga_config"])

    evaluator_factory = lambda seed: create_evaluator(seed, config)

    if args.ray:
        from exp0.training.ray_evaluator import create_ray_evaluator_factory

        evaluator_factory = create_ray_evaluator_factory(
            config=config,
            num_gpus_per_task=args.gpus_per_task,
            ray_address=args.ray_address,
        )

    all_results = {}

    # Single-gene optimization
    for gene_name in config["single_gene"]:
        variant_name = f"single_{gene_name}"
        logger.info("Running single gene optimization", gene=gene_name)
        result = run_sensitivity_variant(
            variant_name=variant_name,
            active_genes={gene_name},
            ga_config_nested=ga_config_nested,
            seeds=seeds,
            evaluator_factory=evaluator_factory,
            base_weights=base_weights,
            output_dir=output_dir,
            config=config,
        )
        all_results[variant_name] = result

    # Gene-pair optimization
    for gene_pair in config["gene_pairs"]:
        gene_a, gene_b = gene_pair
        variant_name = f"pair_{gene_a}_{gene_b}"
        logger.info("Running gene pair optimization", gene_a=gene_a, gene_b=gene_b)
        result = run_sensitivity_variant(
            variant_name=variant_name,
            active_genes={gene_a, gene_b},
            ga_config_nested=ga_config_nested,
            seeds=seeds,
            evaluator_factory=evaluator_factory,
            base_weights=base_weights,
            output_dir=output_dir,
            config=config,
        )
        all_results[variant_name] = result

    # Log summary
    logger.info("Experiment complete", experiment="exp4")
    for gene_name in config["single_gene"]:
        key = f"single_{gene_name}"
        r = all_results[key]
        logger.info(
            "Method result",
            method=key,
            mean=f"{r.mean_fitness:.4f}",
            std=f"{r.std_fitness:.4f}",
        )

    for gene_pair in config["gene_pairs"]:
        key = f"pair_{gene_pair[0]}_{gene_pair[1]}"
        r = all_results[key]
        logger.info(
            "Method result",
            method=key,
            mean=f"{r.mean_fitness:.4f}",
            std=f"{r.std_fitness:.4f}",
        )

    # Save aggregated results
    summary = {
        "experiment_name": exp_config["name"],
        "base_weights": base_weights,
        "variants": {
            name: {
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
