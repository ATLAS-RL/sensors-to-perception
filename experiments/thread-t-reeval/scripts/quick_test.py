"""Illustrative candidate-reconstruction smoke test for the bundled GA winner.

The GA's selected top-1 chromosome (search-phase fitness 0.8426) is bundled in
``data/ga_winner_5d_reward.json``. This script:

  1. Loads the chromosome
  2. Trains a fresh DDQN agent with the chromosome's reward weights at one
     fresh seed
  3. Evaluates the trained agent on a fresh batch of episodes
  4. Reports Delta_paired = search_phase_fitness - reeval_fitness

The bundled source estimate came from a seed-42, 100k-step run. The default
fresh run uses seed 7 and 50k steps, so the printed difference is an
unmatched-budget reconstruction check. It is not one observation from the
paper's canonical n=15 paired-offset cell.

Runtime: roughly 10 minutes on a consumer GPU (e.g. RTX 3090) at the default
50k-timestep fresh-run budget (100 episodes capped at 500 steps, scored over
80 evaluation episodes). CPU-only execution will be substantially slower; we
recommend a GPU.

Usage:
    python scripts/quick_test.py                  # auto-detect device
    python scripts/quick_test.py --device cpu     # force CPU
    python scripts/quick_test.py --seed 7         # different fresh seed
    python scripts/quick_test.py --chromosome-json data/ga_winner_5d_reward.json
    python scripts/quick_test.py --training-timesteps 20000  # even shorter smoke
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import yaml

from exp0.environments.craftax_wrapper import make_craftax_env
from exp0.ga.chromosome import RewardWeightChromosome
from exp0.training.trainer import evaluate_chromosome

DEFAULT_CHROMOSOME = REPO_ROOT / "data" / "ga_winner_5d_reward.json"
CONFIGS = REPO_ROOT / "configs"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 2)[0])
    parser.add_argument("--device", default="auto", help="cuda | cpu | mps | auto")
    parser.add_argument(
        "--chromosome-json",
        type=Path,
        default=DEFAULT_CHROMOSOME,
        help="winner record containing best_chromosome and best_fitness",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=7,
        help="fresh reeval seed (default 7 gives a representative in-range draw; single "
        "retrains of the fragile search winner vary widely and some collapse, see README)",
    )
    parser.add_argument(
        "--training-timesteps",
        type=int,
        default=50000,
        help="fresh-run training budget (default 50k; bundled source estimate used 100k)",
    )
    parser.add_argument("--eval-episodes", type=int, default=80)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s"
    )
    log = logging.getLogger("quick_test")

    np.random.seed(args.seed)
    try:
        import os

        import torch
    except ImportError:
        log.error("PyTorch is required for training. Install via `pip install -e .`")
        return 2

    # Deterministic regime so a fixed --seed reproduces bit-identically (the replay buffer
    # is seeded from the global RNG in exp0/agents/dqn_agent.py). CUBLAS_WORKSPACE_CONFIG
    # must be set before the first CUDA op.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    chromosome_path = args.chromosome_json.expanduser().resolve()
    with chromosome_path.open() as f:
        winner_data = json.load(f)
    chromosome = RewardWeightChromosome.from_dict(winner_data["best_chromosome"])
    search_fitness = float(winner_data["best_fitness"])
    log.info("Loaded winner record from %s", chromosome_path)
    log.info("Search-phase fitness = %.4f", search_fitness)
    log.info("Reward weights: %s", chromosome.get_scaled_weights())

    agent_config = yaml.safe_load((CONFIGS / "agent_dqn.yaml").read_text())
    reward_config = yaml.safe_load((CONFIGS / "reward_intrinsic.yaml").read_text())
    task_config = yaml.safe_load((CONFIGS / "task_craftax.yaml").read_text())

    log.info("Building Craftax-%s env", task_config["craftax"]["variant"])
    env = make_craftax_env(
        variant=task_config["craftax"]["variant"],
        image_size=task_config["craftax"]["image_size"],
        max_episode_steps=task_config["craftax"]["max_episode_steps"],
    )

    log.info(
        "Training DDQN with GA-winner reward weights for %d timesteps (seed=%d)",
        args.training_timesteps,
        args.seed,
    )
    log.info(
        "This takes roughly 10 minutes on a consumer GPU at the default 50k-timestep budget."
    )

    result = evaluate_chromosome(
        chromosome=chromosome,
        env=env,
        agent_config=agent_config,
        reward_config=reward_config,
        training_episodes=10000,  # high cap; training_timesteps is the binding budget
        eval_episodes=args.eval_episodes,
        max_steps_per_episode=task_config["craftax"]["max_episode_steps"],
        device=args.device,
        training_timesteps=args.training_timesteps,
    )

    reeval_fitness = result.compute_fitness()
    delta_pp = (search_fitness - reeval_fitness) * 100

    print()
    print("=" * 70)
    print("Illustrative reconstruction: 5-D reward weights x GA")
    print("=" * 70)
    print(f"  Search-phase fitness:  {search_fitness:.4f}")
    print(f"  Reeval fitness:        {reeval_fitness:.4f}  (single seed = {args.seed})")
    print(f"  Delta_paired:          {delta_pp:+.2f} pp")
    print()
    print("Reference catalogue cell: +8.99 pp, 95% CI [+6.04, +12.23] pp at n=15")
    if chromosome_path == DEFAULT_CHROMOSOME.resolve():
        print(
            "Source/fresh budgets:      100k / "
            f"{args.training_timesteps / 1000:g}k steps"
        )
        print(
            "Interpretation:             unmatched-budget reconstruction smoke, not catalogue draw"
        )
    else:
        print(
            "Interpretation:             verify the custom record's source budget before comparison"
        )
    print("=" * 70)

    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
