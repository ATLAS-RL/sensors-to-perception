"""
Reward Weight Chromosome for GA-based optimization.

This module defines the chromosome structure for encoding intrinsic reward weights
that are optimized through genetic algorithm evolution.
"""

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class GeneConfig:
    """Configuration for a single gene in the chromosome."""

    name: str
    min_scaled: float
    max_scaled: float
    initial_mean: float = 0.5
    initial_std: float = 0.2


# Default gene configurations
DEFAULT_GENE_CONFIGS = [
    GeneConfig(
        "curiosity_weight", min_scaled=0.0, max_scaled=2.0, initial_mean=0.5, initial_std=0.2
    ),
    GeneConfig(
        "exploration_bonus", min_scaled=0.0, max_scaled=1.0, initial_mean=0.3, initial_std=0.15
    ),
    GeneConfig(
        "skill_completion_bonus", min_scaled=0.0, max_scaled=5.0, initial_mean=0.5, initial_std=0.2
    ),
    GeneConfig(
        "death_penalty_scale", min_scaled=0.0, max_scaled=10.0, initial_mean=0.5, initial_std=0.2
    ),
    GeneConfig(
        "action_entropy_weight", min_scaled=0.0, max_scaled=0.1, initial_mean=0.3, initial_std=0.15
    ),
]


@dataclass
class RewardWeightChromosome:
    """
    Chromosome encoding intrinsic reward weights for RL training.

    Genes are stored in normalized [0, 1] range and scaled to their actual
    ranges during evaluation. This ensures uniform mutation and crossover
    operations across all genes.

    Attributes:
        genes: Array of normalized gene values in [0, 1]
        gene_configs: List of GeneConfig objects defining each gene
        fitness: Tuple of fitness values (for multi-objective)
    """

    genes: np.ndarray = field(default_factory=lambda: np.array([]))
    gene_configs: List[GeneConfig] = field(default_factory=lambda: deepcopy(DEFAULT_GENE_CONFIGS))
    fitness: Optional[Tuple[float, ...]] = None

    def __post_init__(self):
        """Initialize genes if not provided."""
        if len(self.genes) == 0:
            self.genes = np.array([0.5] * len(self.gene_configs))

    @classmethod
    def random(
        cls,
        gene_configs: Optional[List[GeneConfig]] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> "RewardWeightChromosome":
        """
        Create a chromosome with random gene values.

        Args:
            gene_configs: Optional custom gene configurations
            rng: Optional numpy random generator for reproducibility

        Returns:
            New chromosome with randomly initialized genes
        """
        if rng is None:
            rng = np.random.default_rng()

        configs = gene_configs if gene_configs is not None else deepcopy(DEFAULT_GENE_CONFIGS)

        genes = np.array(
            [np.clip(rng.normal(cfg.initial_mean, cfg.initial_std), 0.0, 1.0) for cfg in configs]
        )

        return cls(genes=genes, gene_configs=configs)

    @classmethod
    def from_array(
        cls, array: np.ndarray, gene_configs: Optional[List[GeneConfig]] = None
    ) -> "RewardWeightChromosome":
        """
        Create a chromosome from a numpy array.

        Args:
            array: Array of normalized gene values
            gene_configs: Optional custom gene configurations

        Returns:
            New chromosome with the given genes
        """
        configs = gene_configs if gene_configs is not None else deepcopy(DEFAULT_GENE_CONFIGS)
        genes = np.clip(np.array(array), 0.0, 1.0)
        return cls(genes=genes, gene_configs=configs)

    def to_array(self) -> np.ndarray:
        """
        Convert chromosome to numpy array.

        Returns:
            Copy of the genes array
        """
        return self.genes.copy()

    def get_scaled_weights(self) -> Dict[str, float]:
        """
        Get the reward weights scaled to their actual ranges.

        Returns:
            Dictionary mapping gene names to scaled values
        """
        weights = {}
        for gene_val, config in zip(self.genes, self.gene_configs):
            scaled_val = config.min_scaled + gene_val * (config.max_scaled - config.min_scaled)
            weights[config.name] = scaled_val
        return weights

    def get_gene_value(self, name: str, scaled: bool = True) -> float:
        """
        Get a specific gene value by name.

        Args:
            name: Name of the gene
            scaled: Whether to return the scaled value

        Returns:
            Gene value (scaled or normalized)
        """
        for i, config in enumerate(self.gene_configs):
            if config.name == name:
                if scaled:
                    return config.min_scaled + self.genes[i] * (
                        config.max_scaled - config.min_scaled
                    )
                return self.genes[i]
        raise ValueError(f"Unknown gene name: {name}")

    def set_gene_value(self, name: str, value: float, scaled: bool = True) -> None:
        """
        Set a specific gene value by name.

        Args:
            name: Name of the gene
            value: Value to set
            scaled: Whether the value is in scaled range
        """
        for i, config in enumerate(self.gene_configs):
            if config.name == name:
                if scaled:
                    normalized = (value - config.min_scaled) / (
                        config.max_scaled - config.min_scaled
                    )
                    self.genes[i] = np.clip(normalized, 0.0, 1.0)
                else:
                    self.genes[i] = np.clip(value, 0.0, 1.0)
                return
        raise ValueError(f"Unknown gene name: {name}")

    def mutate(
        self,
        sigma: float = 0.1,
        mutation_prob: float = 1.0,
        rng: Optional[np.random.Generator] = None,
    ) -> "RewardWeightChromosome":
        """
        Apply Gaussian mutation to the chromosome.

        Args:
            sigma: Standard deviation for Gaussian noise
            mutation_prob: Probability of mutating each gene
            rng: Optional random generator

        Returns:
            New mutated chromosome
        """
        if rng is None:
            rng = np.random.default_rng()

        new_genes = self.genes.copy()
        mutation_mask = rng.random(len(new_genes)) < mutation_prob
        noise = rng.normal(0, sigma, len(new_genes))
        new_genes[mutation_mask] += noise[mutation_mask]
        new_genes = np.clip(new_genes, 0.0, 1.0)

        return RewardWeightChromosome(genes=new_genes, gene_configs=deepcopy(self.gene_configs))

    def crossover(
        self,
        other: "RewardWeightChromosome",
        crossover_type: str = "uniform",
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple["RewardWeightChromosome", "RewardWeightChromosome"]:
        """
        Perform crossover with another chromosome.

        Args:
            other: The other parent chromosome
            crossover_type: Type of crossover ("uniform", "one_point", "two_point", "blend")
            rng: Optional random generator

        Returns:
            Tuple of two offspring chromosomes
        """
        if rng is None:
            rng = np.random.default_rng()

        if len(self.genes) != len(other.genes):
            raise ValueError("Chromosomes must have the same number of genes")

        if crossover_type == "uniform":
            mask = rng.random(len(self.genes)) < 0.5
            child1_genes = np.where(mask, self.genes, other.genes)
            child2_genes = np.where(mask, other.genes, self.genes)

        elif crossover_type == "one_point":
            point = rng.integers(1, len(self.genes))
            child1_genes = np.concatenate([self.genes[:point], other.genes[point:]])
            child2_genes = np.concatenate([other.genes[:point], self.genes[point:]])

        elif crossover_type == "two_point":
            points = sorted(rng.choice(len(self.genes) - 1, size=2, replace=False) + 1)
            child1_genes = self.genes.copy()
            child2_genes = other.genes.copy()
            child1_genes[points[0] : points[1]] = other.genes[points[0] : points[1]]
            child2_genes[points[0] : points[1]] = self.genes[points[0] : points[1]]

        elif crossover_type == "blend":
            alpha = 0.5
            blend_factor = rng.uniform(-alpha, 1 + alpha, len(self.genes))
            child1_genes = self.genes + blend_factor * (other.genes - self.genes)
            child2_genes = other.genes + blend_factor * (self.genes - other.genes)
            child1_genes = np.clip(child1_genes, 0.0, 1.0)
            child2_genes = np.clip(child2_genes, 0.0, 1.0)

        else:
            raise ValueError(f"Unknown crossover type: {crossover_type}")

        child1 = RewardWeightChromosome(
            genes=child1_genes, gene_configs=deepcopy(self.gene_configs)
        )
        child2 = RewardWeightChromosome(
            genes=child2_genes, gene_configs=deepcopy(self.gene_configs)
        )

        return child1, child2

    def copy(self) -> "RewardWeightChromosome":
        """Create a deep copy of the chromosome."""
        return RewardWeightChromosome(
            genes=self.genes.copy(), gene_configs=deepcopy(self.gene_configs), fitness=self.fitness
        )

    def distance(self, other: "RewardWeightChromosome") -> float:
        """
        Calculate Euclidean distance to another chromosome.

        Args:
            other: Another chromosome

        Returns:
            Euclidean distance in normalized gene space
        """
        return float(np.linalg.norm(self.genes - other.genes))

    def to_dict(self) -> Dict[str, Any]:
        """Convert chromosome to a dictionary for serialization."""
        return {
            "genes": self.genes.tolist(),
            "gene_configs": [
                {
                    "name": cfg.name,
                    "min_scaled": cfg.min_scaled,
                    "max_scaled": cfg.max_scaled,
                    "initial_mean": cfg.initial_mean,
                    "initial_std": cfg.initial_std,
                }
                for cfg in self.gene_configs
            ],
            "fitness": self.fitness,
            "scaled_weights": self.get_scaled_weights(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RewardWeightChromosome":
        """Create chromosome from a dictionary."""
        gene_configs = [GeneConfig(**cfg_data) for cfg_data in data["gene_configs"]]
        return cls(
            genes=np.array(data["genes"]),
            gene_configs=gene_configs,
            fitness=tuple(data["fitness"]) if data.get("fitness") else None,
        )

    def __repr__(self) -> str:
        weights = self.get_scaled_weights()
        weight_str = ", ".join(f"{k}={v:.3f}" for k, v in weights.items())
        fitness_str = f", fitness={self.fitness}" if self.fitness else ""
        return f"RewardWeightChromosome({weight_str}{fitness_str})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RewardWeightChromosome):
            return False
        return np.allclose(self.genes, other.genes)

    def __hash__(self) -> int:
        return hash(tuple(self.genes.round(6)))


class ChromosomeFactory:
    """Factory for creating chromosomes with custom configurations."""

    def __init__(self, gene_configs: Optional[List[GeneConfig]] = None, seed: Optional[int] = None):
        """
        Initialize the factory.

        Args:
            gene_configs: Custom gene configurations
            seed: Random seed for reproducibility
        """
        self.gene_configs = (
            gene_configs if gene_configs is not None else deepcopy(DEFAULT_GENE_CONFIGS)
        )
        self.rng = np.random.default_rng(seed)

    def create_random(self) -> RewardWeightChromosome:
        """Create a random chromosome."""
        return RewardWeightChromosome.random(self.gene_configs, self.rng)

    def create_population(self, size: int) -> List[RewardWeightChromosome]:
        """Create a population of random chromosomes."""
        return [self.create_random() for _ in range(size)]

    def create_from_weights(self, weights: Dict[str, float]) -> RewardWeightChromosome:
        """
        Create a chromosome from scaled weight values.

        Args:
            weights: Dictionary mapping gene names to scaled values

        Returns:
            New chromosome with the specified weights
        """
        chromosome = RewardWeightChromosome(gene_configs=deepcopy(self.gene_configs))
        for name, value in weights.items():
            chromosome.set_gene_value(name, value, scaled=True)
        return chromosome
