"""Quick smoke test using dummy environment."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from atlas_commons import get_logger, setup_logging

from exp0.environments.dummy_env import make_dummy_env
from exp0.ga.chromosome import ChromosomeFactory
from exp0.ga.evolution import EvolutionEngine, FitnessResult

logger = get_logger(__name__)


def fake_fitness_fn(chromosome):
    """Fake fitness using random values (no real training)."""
    rng = np.random.default_rng()
    return FitnessResult(
        success_rate=rng.random() * 0.5,
        efficiency=rng.random(),
        average_reward=rng.random(),
        episodes_completed=10,
        total_steps=1000,
    )


def main():
    setup_logging()
    logger.info("Starting quick smoke test")

    # Test 1: Chromosome creation and operations
    logger.info("Testing chromosome operations")
    factory = ChromosomeFactory(seed=42)
    pop = factory.create_population(4)
    logger.info("Population created", size=len(pop))
    c1, c2 = pop[0].crossover(pop[1])
    mutated = c1.mutate(sigma=0.1)
    logger.info("Crossover and mutation OK")
    logger.info("Weights", **mutated.get_scaled_weights())

    # Test 2: Dummy environment
    logger.info("Testing dummy environment")
    env = make_dummy_env(max_episode_steps=100)
    obs, info = env.reset(seed=42)
    logger.info("Environment reset", obs_shape=obs.shape, obs_dtype=str(obs.dtype))
    total_reward = 0
    for i in range(50):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if terminated or truncated:
            break
    logger.info("Environment run complete", steps=i + 1, total_reward=f"{total_reward:.2f}")
    env.close()

    # Test 3: Mini GA evolution
    logger.info("Testing mini GA evolution")
    engine = EvolutionEngine(population_size=4, elite_size=1, seed=42)
    engine.initialize_population()
    for gen in range(3):
        stats = engine.evolve_generation(fake_fitness_fn)
        logger.info(
            "Generation complete",
            gen=gen,
            best_fitness=f"{stats.best_fitness:.4f}",
            avg=f"{stats.avg_fitness:.4f}",
        )
    best = engine.get_best_chromosomes(1)[0]
    logger.info("Best weights", **best.get_scaled_weights())

    logger.info("All tests passed")


if __name__ == "__main__":
    main()
