"""
Multi-seed experiment runner with resumability.

Orchestrates running optimization methods across multiple seeds and aggregating results.
Each seed run sets global seeds, creates an evaluator, runs the optimizer, and saves
the result to disk. If a result file already exists the seed is skipped, which makes
the runner fully resumable after interruptions.

Logging is handled via structlog (see :mod:`atlas_commons.runtime.logging`).
"""

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
from atlas_commons import (
    finish_wandb_run,
    get_logger,
    init_wandb_run,
)
from atlas_commons import seed_everything as set_all_seeds

from ..baselines.bayesian_opt import BayesianOptimizer
from ..baselines.fixed_weights import get_fixed_chromosome
from ..baselines.random_search import RandomSearchOptimizer
from ..ga.chromosome import GeneConfig, RewardWeightChromosome
from ..ga.evolution import FitnessResult, GenerationStats, create_evolution_engine

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class SeedResult:
    """Result from a single seed run."""

    seed: int
    method: str
    best_chromosome: Dict[str, Any]  # chromosome.to_dict()
    best_fitness: float
    best_fitness_result: Dict[str, Any]  # FitnessResult fields
    wall_time: float
    n_evaluations: int
    generation_stats: Optional[List[Dict[str, Any]]] = None  # GA only
    all_fitnesses: List[float] = field(default_factory=list)


@dataclass
class MethodResult:
    """Aggregated results across seeds for one method."""

    method: str
    seed_results: List[SeedResult]

    @property
    def best_fitnesses(self) -> List[float]:
        return [r.best_fitness for r in self.seed_results]

    @property
    def mean_fitness(self) -> float:
        return float(np.mean(self.best_fitnesses))

    @property
    def std_fitness(self) -> float:
        return float(np.std(self.best_fitnesses))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "method": self.method,
            "mean_fitness": self.mean_fitness,
            "std_fitness": self.std_fitness,
            "seed_results": [asdict(r) for r in self.seed_results],
        }


@dataclass
class ExperimentResult:
    """Results from a full experiment (multiple methods x multiple seeds)."""

    experiment_name: str
    method_results: Dict[str, MethodResult]
    config: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "experiment_name": self.experiment_name,
            "config": self.config,
            "methods": {name: r.to_dict() for name, r in self.method_results.items()},
        }

    def save(self, path: Path) -> None:
        """Persist the full experiment result as JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _fitness_result_to_dict(result: FitnessResult) -> Dict[str, Any]:
    """Convert a FitnessResult to a plain dictionary."""
    return {
        "success_rate": result.success_rate,
        "efficiency": result.efficiency,
        "average_reward": result.average_reward,
        "episodes_completed": result.episodes_completed,
        "total_steps": result.total_steps,
        "extra_metrics": result.extra_metrics,
    }


def _generation_stats_to_dict(stats: GenerationStats) -> Dict[str, Any]:
    """Convert a GenerationStats to a plain dictionary."""
    return {
        "generation": stats.generation,
        "best_fitness": stats.best_fitness,
        "avg_fitness": stats.avg_fitness,
        "std_fitness": stats.std_fitness,
        "min_fitness": stats.min_fitness,
        "max_fitness": stats.max_fitness,
        "best_chromosome": stats.best_chromosome,
        "population_diversity": stats.population_diversity,
    }


# ---------------------------------------------------------------------------
# ExperimentRunner
# ---------------------------------------------------------------------------


class ExperimentRunner:
    """
    Runs optimization experiments across multiple seeds with resumability.

    Results are saved to ``output_dir / method / seed_XXXX / results.json``.
    If a result file already exists, that seed is skipped (resumability).

    The runner does **not** handle parallelism across seeds -- that is left to
    the calling experiment script.

    Args:
        output_dir: Base directory for all experiment outputs.
        seeds: List of random seeds to evaluate.  Defaults to five
            commonly-used seeds.
        verbose: Print progress information to stdout.
    """

    def __init__(
        self,
        output_dir: Path,
        seeds: Optional[List[int]] = None,
        verbose: bool = True,
        use_wandb: bool = False,
        wandb_project: str = "ga-reward-weights-exp",
        wandb_notes: Optional[str] = None,
        wandb_tags: Optional[List[str]] = None,
    ):
        self.output_dir = Path(output_dir)
        self.seeds = seeds or [42, 123, 456, 789, 1337]
        self.verbose = verbose
        self.use_wandb = use_wandb
        self.wandb_project = wandb_project
        self.wandb_notes = wandb_notes
        self.wandb_tags = wandb_tags or []
        self._experiment_name = "default"

    # ----- path helpers ----------------------------------------------------

    def _seed_result_path(self, method: str, seed: int) -> Path:
        """Return the canonical result path for a (method, seed) pair."""
        return self.output_dir / method / f"seed_{seed:04d}" / "results.json"

    # ----- persistence -----------------------------------------------------

    def _load_seed_result(self, method: str, seed: int) -> Optional[SeedResult]:
        """Load an existing result if available (for resumability)."""
        path = self._seed_result_path(method, seed)
        if not path.exists():
            return None
        try:
            with open(path) as f:
                data = json.load(f)
            # Ensure all_fitnesses is present (may be missing in old results)
            data.setdefault("all_fitnesses", [])
            return SeedResult(
                seed=data["seed"],
                method=data["method"],
                best_chromosome=data["best_chromosome"],
                best_fitness=float(data["best_fitness"]),
                best_fitness_result=data["best_fitness_result"],
                wall_time=float(data["wall_time"]),
                n_evaluations=int(data["n_evaluations"]),
                generation_stats=data.get("generation_stats"),
                all_fitnesses=[float(f) for f in data.get("all_fitnesses", [])],
            )
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            logger.warning("Failed to load cached result", path=str(path), error=str(exc))
            return None

    def _save_seed_result(self, method: str, seed: int, result: SeedResult) -> None:
        """Save a single seed result to disk."""
        path = self._seed_result_path(method, seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(asdict(result), f, indent=2, default=str)

    # ----- GA --------------------------------------------------------------

    def run_ga(
        self,
        evaluator_factory: Callable[[int], Callable[[RewardWeightChromosome], FitnessResult]],
        ga_config: Dict[str, Any],
        gene_configs: Optional[List[GeneConfig]] = None,
    ) -> MethodResult:
        """
        Run GA optimization across all seeds.

        Args:
            evaluator_factory: ``seed -> callable(chromosome) -> FitnessResult``.
            ga_config: Configuration dict for :func:`create_evolution_engine`.
            gene_configs: Optional custom gene configurations.

        Returns:
            Aggregated :class:`MethodResult` over all seeds.
        """
        method = "ga"
        seed_results: List[SeedResult] = []

        for seed in self.seeds:
            cached = self._load_seed_result(method, seed)
            if cached is not None:
                logger.info(
                    "Loaded cached result",
                    method="GA",
                    seed=seed,
                    fitness=f"{cached.best_fitness:.4f}",
                )
                seed_results.append(cached)
                continue

            logger.info("Starting optimization", method="GA", seed=seed)
            set_all_seeds(seed)

            wandb_run = init_wandb_run(
                project=self.wandb_project,
                experiment_name=self._experiment_name,
                method_or_condition=method,
                seed=seed,
                config=ga_config,
                notes=self.wandb_notes,
                extra_tags=self.wandb_tags,
                enabled=self.use_wandb,
                output_dir=str(self.output_dir),
            )

            engine = create_evolution_engine(ga_config, gene_configs)
            engine.initialize_population()

            evaluator = evaluator_factory(seed)
            all_fitnesses: List[float] = []

            generations = ga_config.get("evolution", {}).get("generations", 20)
            t_start = time.monotonic()

            def _ga_callback(gen: int, stats: GenerationStats) -> bool:
                all_fitnesses.append(stats.best_fitness)
                logger.info(
                    "Generation complete",
                    gen=f"{gen + 1}/{generations}",
                    best=f"{stats.best_fitness:.4f}",
                    avg=f"{stats.avg_fitness:.4f}",
                    diversity=f"{stats.population_diversity:.4f}",
                )
                if wandb_run:
                    wandb_run.log(
                        {
                            "generation/best_fitness": stats.best_fitness,
                            "generation/avg_fitness": stats.avg_fitness,
                            "generation/std_fitness": stats.std_fitness,
                            "generation/min_fitness": stats.min_fitness,
                            "generation/max_fitness": stats.max_fitness,
                            "generation/population_diversity": stats.population_diversity,
                        },
                        step=gen + 1,
                    )
                return False  # never early-stop

            engine.run(evaluator, generations=generations, callback=_ga_callback)

            wall_time = time.monotonic() - t_start

            best = engine.best_ever
            # Re-evaluate the best chromosome to get a clean FitnessResult
            best_fitness_result = evaluator(best)
            best_fitness = best_fitness_result.compute_fitness()

            # Compute total evaluations: initial population + (pop_size - elite_size) per generation
            pop_size = engine.population_size
            elite_size = engine.elite_size
            n_evaluations = pop_size + generations * (pop_size - elite_size)

            gen_stats_dicts = [_generation_stats_to_dict(s) for s in engine.history]

            result = SeedResult(
                seed=seed,
                method=method,
                best_chromosome=best.to_dict(),
                best_fitness=best_fitness,
                best_fitness_result=_fitness_result_to_dict(best_fitness_result),
                wall_time=wall_time,
                n_evaluations=n_evaluations,
                generation_stats=gen_stats_dicts,
                all_fitnesses=all_fitnesses,
            )
            self._save_seed_result(method, seed, result)
            seed_results.append(result)

            if wandb_run:
                wandb_run.summary.update(
                    {
                        "best_fitness": best_fitness,
                        "success_rate": best_fitness_result.success_rate,
                        "efficiency": best_fitness_result.efficiency,
                        "avg_reward": best_fitness_result.average_reward,
                        "wall_time": wall_time,
                        "n_evaluations": n_evaluations,
                        "best_weights": best.to_dict(),
                    }
                )
            finish_wandb_run(wandb_run)

            logger.info(
                "Seed complete",
                method="GA",
                seed=seed,
                fitness=f"{best_fitness:.4f}",
                wall_time=f"{wall_time:.1f}s",
            )

        return MethodResult(method=method, seed_results=seed_results)

    # ----- Random search ---------------------------------------------------

    def run_random_search(
        self,
        evaluator_factory: Callable[[int], Callable[[RewardWeightChromosome], FitnessResult]],
        n_evaluations: int = 92,
        gene_configs: Optional[List[GeneConfig]] = None,
    ) -> MethodResult:
        """
        Run random search across all seeds.

        Args:
            evaluator_factory: ``seed -> callable(chromosome) -> FitnessResult``.
            n_evaluations: Number of random samples per seed.
            gene_configs: Optional custom gene configurations.

        Returns:
            Aggregated :class:`MethodResult` over all seeds.
        """
        method = "random_search"
        seed_results: List[SeedResult] = []

        for seed in self.seeds:
            cached = self._load_seed_result(method, seed)
            if cached is not None:
                logger.info(
                    "Loaded cached result",
                    method="RandomSearch",
                    seed=seed,
                    fitness=f"{cached.best_fitness:.4f}",
                )
                seed_results.append(cached)
                continue

            logger.info(
                "Starting optimization",
                method="RandomSearch",
                seed=seed,
                n_evaluations=n_evaluations,
            )
            set_all_seeds(seed)

            wandb_run = init_wandb_run(
                project=self.wandb_project,
                experiment_name=self._experiment_name,
                method_or_condition=method,
                seed=seed,
                config={"n_evaluations": n_evaluations},
                notes=self.wandb_notes,
                extra_tags=self.wandb_tags,
                enabled=self.use_wandb,
                output_dir=str(self.output_dir),
            )

            evaluator = evaluator_factory(seed)
            all_fitnesses: List[float] = []
            best_so_far = float("-inf")

            def _rs_progress(step: int, total: int, fitness: float) -> None:
                nonlocal best_so_far
                all_fitnesses.append(fitness)
                best_so_far = max(best_so_far, fitness)
                if step % max(1, total // 10) == 0:
                    logger.info(
                        "Search progress",
                        step=step,
                        total=total,
                        fitness=f"{fitness:.4f}",
                    )
                if wandb_run:
                    wandb_run.log(
                        {
                            "search/current_fitness": fitness,
                            "search/best_fitness_so_far": best_so_far,
                        },
                        step=step,
                    )

            optimizer = RandomSearchOptimizer(
                gene_configs=gene_configs,
                n_evaluations=n_evaluations,
                seed=seed,
            )

            t_start = time.monotonic()
            rs_result = optimizer.run(evaluator, progress_callback=_rs_progress)
            wall_time = time.monotonic() - t_start

            # Re-evaluate the best candidate, mirroring the GA path, so best_fitness
            # is a fresh out-of-search estimate for every method. Until 2026-07-12
            # RS/BO stored the in-search max while GA stored a re-eval (audit F4),
            # an asymmetric comparison under the winner's curse; Run 014 predates
            # this fix. The in-search max stays recoverable from all_fitnesses.
            best_fitness_result = evaluator(rs_result.best_chromosome)
            best_fitness = best_fitness_result.compute_fitness()

            result = SeedResult(
                seed=seed,
                method=method,
                best_chromosome=rs_result.best_chromosome.to_dict(),
                best_fitness=best_fitness,
                best_fitness_result=_fitness_result_to_dict(best_fitness_result),
                wall_time=wall_time,
                n_evaluations=rs_result.n_evaluations,
                generation_stats=None,
                all_fitnesses=all_fitnesses,
            )
            self._save_seed_result(method, seed, result)
            seed_results.append(result)

            if wandb_run:
                wandb_run.summary.update(
                    {
                        "best_fitness": best_fitness,
                        "success_rate": best_fitness_result.success_rate,
                        "efficiency": best_fitness_result.efficiency,
                        "avg_reward": best_fitness_result.average_reward,
                        "wall_time": wall_time,
                        "n_evaluations": rs_result.n_evaluations,
                        "best_weights": rs_result.best_chromosome.to_dict(),
                    }
                )
            finish_wandb_run(wandb_run)

            logger.info(
                "Seed complete",
                method="RandomSearch",
                seed=seed,
                fitness=f"{rs_result.best_fitness:.4f}",
                wall_time=f"{wall_time:.1f}s",
            )

        return MethodResult(method=method, seed_results=seed_results)

    # ----- Bayesian optimization -------------------------------------------

    def run_bayesian_opt(
        self,
        evaluator_factory: Callable[[int], Callable[[RewardWeightChromosome], FitnessResult]],
        n_trials: int = 92,
        gene_configs: Optional[List[GeneConfig]] = None,
    ) -> MethodResult:
        """
        Run Bayesian optimization across all seeds.

        Args:
            evaluator_factory: ``seed -> callable(chromosome) -> FitnessResult``.
            n_trials: Number of TPE trials per seed.
            gene_configs: Optional custom gene configurations.

        Returns:
            Aggregated :class:`MethodResult` over all seeds.
        """
        method = "bayesian_opt"
        seed_results: List[SeedResult] = []

        for seed in self.seeds:
            cached = self._load_seed_result(method, seed)
            if cached is not None:
                logger.info(
                    "Loaded cached result",
                    method="BayesianOpt",
                    seed=seed,
                    fitness=f"{cached.best_fitness:.4f}",
                )
                seed_results.append(cached)
                continue

            logger.info(
                "Starting optimization",
                method="BayesianOpt",
                seed=seed,
                n_trials=n_trials,
            )
            set_all_seeds(seed)

            wandb_run = init_wandb_run(
                project=self.wandb_project,
                experiment_name=self._experiment_name,
                method_or_condition=method,
                seed=seed,
                config={"n_trials": n_trials},
                notes=self.wandb_notes,
                extra_tags=self.wandb_tags,
                enabled=self.use_wandb,
                output_dir=str(self.output_dir),
            )

            evaluator = evaluator_factory(seed)
            all_fitnesses: List[float] = []
            best_so_far = float("-inf")

            def _bo_progress(step: int, total: int, fitness: float) -> None:
                nonlocal best_so_far
                all_fitnesses.append(fitness)
                best_so_far = max(best_so_far, fitness)
                if step % max(1, total // 10) == 0:
                    logger.info(
                        "Search progress",
                        step=step,
                        total=total,
                        fitness=f"{fitness:.4f}",
                    )
                if wandb_run:
                    wandb_run.log(
                        {
                            "search/current_fitness": fitness,
                            "search/best_fitness_so_far": best_so_far,
                        },
                        step=step,
                    )

            optimizer = BayesianOptimizer(
                gene_configs=gene_configs,
                n_trials=n_trials,
                seed=seed,
            )

            t_start = time.monotonic()
            bo_result = optimizer.run(evaluator, progress_callback=_bo_progress)
            wall_time = time.monotonic() - t_start

            # Fresh re-eval of the best candidate, symmetric with the GA/RS paths
            # (audit F4; see the RS branch above for the full rationale).
            best_fitness_result = evaluator(bo_result.best_chromosome)
            best_fitness = best_fitness_result.compute_fitness()

            result = SeedResult(
                seed=seed,
                method=method,
                best_chromosome=bo_result.best_chromosome.to_dict(),
                best_fitness=best_fitness,
                best_fitness_result=_fitness_result_to_dict(best_fitness_result),
                wall_time=wall_time,
                n_evaluations=bo_result.n_trials,
                generation_stats=None,
                all_fitnesses=all_fitnesses,
            )
            self._save_seed_result(method, seed, result)
            seed_results.append(result)

            if wandb_run:
                wandb_run.summary.update(
                    {
                        "best_fitness": best_fitness,
                        "success_rate": best_fitness_result.success_rate,
                        "efficiency": best_fitness_result.efficiency,
                        "avg_reward": best_fitness_result.average_reward,
                        "wall_time": wall_time,
                        "n_evaluations": bo_result.n_trials,
                        "best_weights": bo_result.best_chromosome.to_dict(),
                    }
                )
            finish_wandb_run(wandb_run)

            logger.info(
                "Seed complete",
                method="BayesianOpt",
                seed=seed,
                fitness=f"{bo_result.best_fitness:.4f}",
                wall_time=f"{wall_time:.1f}s",
            )

        return MethodResult(method=method, seed_results=seed_results)

    # ----- Fixed weights ---------------------------------------------------

    def run_fixed_weights(
        self,
        evaluator_factory: Callable[[int], Callable[[RewardWeightChromosome], FitnessResult]],
        config_name: str,
        gene_configs: Optional[List[GeneConfig]] = None,
        eval_episodes: int = 100,
    ) -> MethodResult:
        """
        Evaluate a fixed weight configuration across all seeds.

        The same chromosome is evaluated once per seed (no optimization loop),
        which provides a deterministic baseline for statistical comparison.

        Args:
            evaluator_factory: ``seed -> callable(chromosome) -> FitnessResult``.
            config_name: Name of the fixed configuration (see
                :data:`~src.baselines.fixed_weights.FIXED_CONFIGS`).
            gene_configs: Optional custom gene configurations.
            eval_episodes: Number of evaluation episodes (informational; the
                evaluator controls the actual episode count).

        Returns:
            Aggregated :class:`MethodResult` over all seeds.
        """
        method = f"fixed_{config_name}"
        seed_results: List[SeedResult] = []

        chromosome = get_fixed_chromosome(config_name, gene_configs=gene_configs)

        for seed in self.seeds:
            cached = self._load_seed_result(method, seed)
            if cached is not None:
                logger.info(
                    "Loaded cached result",
                    method=f"Fixed:{config_name}",
                    seed=seed,
                    fitness=f"{cached.best_fitness:.4f}",
                )
                seed_results.append(cached)
                continue

            logger.info(
                "Evaluating fixed weights",
                method=f"Fixed:{config_name}",
                seed=seed,
            )
            set_all_seeds(seed)

            wandb_run = init_wandb_run(
                project=self.wandb_project,
                experiment_name=self._experiment_name,
                method_or_condition=method,
                seed=seed,
                config={"config_name": config_name},
                notes=self.wandb_notes,
                extra_tags=self.wandb_tags,
                enabled=self.use_wandb,
                output_dir=str(self.output_dir),
            )

            evaluator = evaluator_factory(seed)

            t_start = time.monotonic()
            fitness_result = evaluator(chromosome)
            wall_time = time.monotonic() - t_start

            fitness = fitness_result.compute_fitness()

            result = SeedResult(
                seed=seed,
                method=method,
                best_chromosome=chromosome.to_dict(),
                best_fitness=fitness,
                best_fitness_result=_fitness_result_to_dict(fitness_result),
                wall_time=wall_time,
                n_evaluations=1,
                generation_stats=None,
                all_fitnesses=[fitness],
            )
            self._save_seed_result(method, seed, result)
            seed_results.append(result)

            if wandb_run:
                wandb_run.summary.update(
                    {
                        "best_fitness": fitness,
                        "success_rate": fitness_result.success_rate,
                        "efficiency": fitness_result.efficiency,
                        "avg_reward": fitness_result.average_reward,
                        "wall_time": wall_time,
                    }
                )
            finish_wandb_run(wandb_run)

            logger.info(
                "Seed complete",
                method=f"Fixed:{config_name}",
                seed=seed,
                fitness=f"{fitness:.4f}",
                wall_time=f"{wall_time:.1f}s",
            )

        return MethodResult(method=method, seed_results=seed_results)

    # ----- Full experiment -------------------------------------------------

    def run_experiment(
        self,
        experiment_name: str,
        methods: Dict[str, Dict[str, Any]],
        evaluator_factory: Callable[[int], Callable[[RewardWeightChromosome], FitnessResult]],
        config: Optional[Dict[str, Any]] = None,
    ) -> ExperimentResult:
        """
        Run a full experiment with multiple methods.

        ``methods`` maps user-chosen names to their configuration dicts.
        Each dict must contain a ``"type"`` key that selects the optimization
        method, plus method-specific parameters::

            {
                "ga": {
                    "type": "ga",
                    "ga_config": { ... },
                    "gene_configs": None,
                },
                "random": {
                    "type": "random_search",
                    "n_evaluations": 92,
                },
                "bo": {
                    "type": "bayesian_opt",
                    "n_trials": 92,
                },
                "hand_tuned": {
                    "type": "fixed",
                    "config_name": "hand_tuned",
                },
            }

        Args:
            experiment_name: Human-readable name for the experiment.
            methods: Mapping of method names to their configuration.
            evaluator_factory: ``seed -> callable(chromosome) -> FitnessResult``.
            config: Optional experiment-wide configuration to store in the
                result for provenance.

        Returns:
            :class:`ExperimentResult` containing all method results.
        """
        self._experiment_name = experiment_name
        logger.info("Starting experiment", experiment=experiment_name)
        logger.info(
            "Experiment config",
            seeds=self.seeds,
            methods=list(methods.keys()),
        )

        method_results: Dict[str, MethodResult] = {}

        for name, method_cfg in methods.items():
            method_type = method_cfg["type"]
            logger.info("Starting method", method=name, type=method_type)

            if method_type == "ga":
                result = self.run_ga(
                    evaluator_factory=evaluator_factory,
                    ga_config=method_cfg.get("ga_config", {}),
                    gene_configs=method_cfg.get("gene_configs"),
                )

            elif method_type == "random_search":
                result = self.run_random_search(
                    evaluator_factory=evaluator_factory,
                    n_evaluations=method_cfg.get("n_evaluations", 92),
                    gene_configs=method_cfg.get("gene_configs"),
                )

            elif method_type == "bayesian_opt":
                result = self.run_bayesian_opt(
                    evaluator_factory=evaluator_factory,
                    n_trials=method_cfg.get("n_trials", 92),
                    gene_configs=method_cfg.get("gene_configs"),
                )

            elif method_type == "fixed":
                result = self.run_fixed_weights(
                    evaluator_factory=evaluator_factory,
                    config_name=method_cfg["config_name"],
                    gene_configs=method_cfg.get("gene_configs"),
                    eval_episodes=method_cfg.get("eval_episodes", 100),
                )

            else:
                raise ValueError(f"Unknown method type: {method_type!r}")

            method_results[name] = result
            logger.info(
                "Method complete",
                method=name,
                mean=f"{result.mean_fitness:.4f}",
                std=f"{result.std_fitness:.4f}",
            )

        experiment_result = ExperimentResult(
            experiment_name=experiment_name,
            method_results=method_results,
            config=config or {},
        )

        # Save the aggregated experiment result alongside individual seed results
        summary_path = self.output_dir / f"{experiment_name}_summary.json"
        experiment_result.save(summary_path)
        logger.info("Experiment summary saved", path=str(summary_path))

        return experiment_result
