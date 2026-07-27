"""
Fixed-weight baseline configurations for evaluation.

Provides named sets of reward weights that serve as comparison baselines
against GA-optimized solutions. Includes hand-tuned, ablation (single-gene
dominant), and previously evolved configurations.
"""

from copy import deepcopy
from typing import Dict, List, Optional

from ..ga.chromosome import (
    ChromosomeFactory,
    GeneConfig,
    RewardWeightChromosome,
)

# Named fixed-weight configurations (values are in scaled space)
FIXED_CONFIGS: Dict[str, Dict[str, float]] = {
    "hand_tuned": {
        "curiosity_weight": 1.0,
        "exploration_bonus": 0.5,
        "skill_completion_bonus": 2.0,
        "death_penalty_scale": 5.0,
        "action_entropy_weight": 0.05,
    },
    "uniform": {
        "curiosity_weight": 1.0,
        "exploration_bonus": 1.0,
        "skill_completion_bonus": 1.0,
        "death_penalty_scale": 1.0,
        "action_entropy_weight": 1.0,
    },
    "extrinsic_only": {
        "curiosity_weight": 0.0,
        "exploration_bonus": 0.0,
        "skill_completion_bonus": 0.0,
        "death_penalty_scale": 0.0,
        "action_entropy_weight": 0.0,
    },
    "curiosity_dominant": {
        "curiosity_weight": 2.0,
        "exploration_bonus": 0.0,
        "skill_completion_bonus": 0.0,
        "death_penalty_scale": 0.0,
        "action_entropy_weight": 0.0,
    },
    "skill_dominant": {
        "curiosity_weight": 0.0,
        "exploration_bonus": 0.0,
        "skill_completion_bonus": 5.0,
        "death_penalty_scale": 0.0,
        "action_entropy_weight": 0.0,
    },
    "ga_evolved": {
        "curiosity_weight": 0.484,
        "exploration_bonus": 0.261,
        "skill_completion_bonus": 3.203,
        "death_penalty_scale": 1.968,
        "action_entropy_weight": 0.017,
    },
}


def get_fixed_chromosome(
    name: str,
    gene_configs: Optional[List[GeneConfig]] = None,
) -> RewardWeightChromosome:
    """
    Create a chromosome from a named fixed-weight configuration.

    Args:
        name: Key into FIXED_CONFIGS (e.g. "hand_tuned", "extrinsic_only").
        gene_configs: Optional custom gene configurations. Defaults to
            DEFAULT_GENE_CONFIGS.

    Returns:
        RewardWeightChromosome with the specified scaled weights.

    Raises:
        KeyError: If *name* is not a recognized configuration.
    """
    if name not in FIXED_CONFIGS:
        available = ", ".join(sorted(FIXED_CONFIGS.keys()))
        raise KeyError(f"Unknown fixed config '{name}'. Available configs: {available}")

    weights = FIXED_CONFIGS[name]
    factory = ChromosomeFactory(gene_configs=deepcopy(gene_configs) if gene_configs else None)
    return factory.create_from_weights(weights)


def get_all_fixed_chromosomes(
    gene_configs: Optional[List[GeneConfig]] = None,
) -> Dict[str, RewardWeightChromosome]:
    """
    Create chromosomes for every named fixed configuration.

    Args:
        gene_configs: Optional custom gene configurations.

    Returns:
        Dictionary mapping config names to their chromosomes.
    """
    return {name: get_fixed_chromosome(name, gene_configs) for name in FIXED_CONFIGS}


def list_configs() -> List[str]:
    """List available fixed config names."""
    return list(FIXED_CONFIGS.keys())
