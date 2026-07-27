"""Run a search on YAHPO LCBench, then paired-offset reeval the top-1 candidate
at two independent seed offsets (3 base seeds each).

Supports four optimisers via --optimiser:
    bayesian_opt    Optuna TPESampler
    random_search   Optuna RandomSampler
    cma_es          Optuna CmaEsSampler
    ga              hand-rolled tournament-3 GA on the [0, 1]^8 normalised space

YAHPO's lcbench surrogate is deterministic given the config. To exercise the
paired-offset diagnostic on a tabular HPO benchmark we inject seed-conditioned
Gaussian noise (default sigma=0.02 on [0,1]-normalised val_accuracy) on top of
the surrogate output, simulating train-run variance. This mirrors the standard
tabular-HPO workflow for selection-bias studies (Bouthillier 2021, Cooper 2021).

Output schema matches exp-1's existing tmp/phase1-full/<method>/seed_<NNNN>/
{results,reevaluation,reevaluation_b}.json so per_seed_mean_gaps() in
papers/.../scripts/bootstrap_gap_cis.py reads it unchanged. Output directory
encodes the (instance, optimiser) tuple so the four optimisers coexist per
instance:
    tmp/phase1-full/yahpo_lcbench_<instance>_<optimiser>/seed_<NNNN>/

Usage:
    /home/ivantha/.venv-yahpo/bin/python scripts/run_yahpo_cell.py \\
        --seed 42 --instance 167190 --optimiser cma_es

Resumable: skips when results.json already exists at the output path.
"""

from __future__ import annotations

import argparse
import json
import math
import socket
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import optuna
from yahpo_gym import benchmark_set

# Eight LCBench hyperparameters in fixed order. Each tuple: name, kind, lo, hi.
# Kinds: int_log, int_lin, float_log, float_lin. The GA operates on a [0, 1]^8
# normalised vector; decode() maps it to the YAHPO config dict. Optuna samplers
# use suggest_int / suggest_float directly via the trial API.
PARAM_SPECS: list[tuple[str, str, float, float]] = [
    ("batch_size", "int_log", 16, 512),
    ("epoch", "int_lin", 1, 52),
    ("learning_rate", "float_log", 1e-4, 1e-1),
    ("max_dropout", "float_lin", 0.0, 1.0),
    ("max_units", "int_log", 64, 1024),
    ("momentum", "float_lin", 0.1, 0.99),
    ("num_layers", "int_lin", 1, 5),
    ("weight_decay", "float_lin", 1e-5, 1e-1),
]


def query_lcbench(b, params: dict, noise_seed: int, sigma: float) -> float:
    cfg = dict(params, OpenML_task_id=b.instance)
    raw = b.objective_function(cfg)[0]["val_accuracy"] / 100.0
    rng = np.random.default_rng(noise_seed)
    return float(np.clip(raw + rng.normal(0.0, sigma), 0.0, 1.0))


def decode(x: np.ndarray) -> dict:
    """Map a [0, 1]^8 vector to the LCBench parameter dict (used by GA).

    Float values are clipped to [lo, hi] to absorb the one-ULP overshoot from
    log/linear interpolation at the boundary (e.g. exp(log(1e-1)) ~ 1e-1 + 6e-17
    at xi=1.0 trips YAHPO's UniformFloat range check).
    """
    params: dict = {}
    for xi, (name, kind, lo, hi) in zip(x, PARAM_SPECS):
        xi = float(np.clip(xi, 0.0, 1.0))
        if kind == "int_log":
            v = int(round(math.exp(math.log(lo) + xi * (math.log(hi) - math.log(lo)))))
            params[name] = max(int(lo), min(int(hi), v))
        elif kind == "int_lin":
            v = int(round(lo + xi * (hi - lo)))
            params[name] = max(int(lo), min(int(hi), v))
        elif kind == "float_log":
            v = math.exp(math.log(lo) + xi * (math.log(hi) - math.log(lo)))
            params[name] = float(min(float(hi), max(float(lo), v)))
        elif kind == "float_lin":
            v = lo + xi * (hi - lo)
            params[name] = float(min(float(hi), max(float(lo), v)))
    return params


def suggest_optuna(trial: optuna.Trial) -> dict:
    """Optuna-side parameter suggestion (matches PARAM_SPECS)."""
    return {
        "batch_size": trial.suggest_int("batch_size", 16, 512, log=True),
        "epoch": trial.suggest_int("epoch", 1, 52),
        "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-1, log=True),
        "max_dropout": trial.suggest_float("max_dropout", 0.0, 1.0),
        "max_units": trial.suggest_int("max_units", 64, 1024, log=True),
        "momentum": trial.suggest_float("momentum", 0.1, 0.99),
        "num_layers": trial.suggest_int("num_layers", 1, 5),
        "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-1),
    }


def make_optuna_objective(b, search_seed: int, sigma: float, history: list[dict]):
    def objective(trial: optuna.Trial) -> float:
        params = suggest_optuna(trial)
        noise_seed = (search_seed * 100_000) + trial.number
        fitness = query_lcbench(b, params, noise_seed, sigma)
        history.append({"i": trial.number + 1, "fitness": fitness, "params": params})
        return fitness

    return objective


def run_optuna(
    sampler: optuna.samplers.BaseSampler, b, seed: int, budget: int, sigma: float
) -> tuple[dict, float, list[dict]]:
    history: list[dict] = []
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(
        make_optuna_objective(b, seed, sigma, history), n_trials=budget, show_progress_bar=False
    )
    return study.best_params, float(study.best_value), history


def run_ga(
    b,
    seed: int,
    budget: int,
    sigma: float,
    population_size: int = 10,
    tournament_size: int = 3,
    crossover_prob: float = 0.7,
    mutation_prob: float = 0.3,
    mutation_sigma: float = 0.1,
) -> tuple[dict, float, list[dict]]:
    """Tournament-3 GA on the [0, 1]^8 normalised space.

    Defaults mirror exp-1's `ga.py` settings (pop=10/12 with elite=1-2; we use
    pop=10 to match YAHPO's typical search budget of 50 trials at 5 generations).
    """
    rng = np.random.default_rng(seed)
    history: list[dict] = []
    trial_idx = 0

    def eval_one(x: np.ndarray) -> float:
        nonlocal trial_idx
        params = decode(x)
        noise_seed = (seed * 100_000) + trial_idx
        fitness = query_lcbench(b, params, noise_seed, sigma)
        history.append({"i": trial_idx + 1, "fitness": fitness, "params": params})
        trial_idx += 1
        return fitness

    pop = rng.uniform(0.0, 1.0, size=(population_size, 8))
    fits = np.array([eval_one(x) for x in pop])

    while trial_idx < budget:
        n_offspring = min(population_size, budget - trial_idx)
        if n_offspring <= 0:
            break

        new_pop = []
        new_fits = []
        elite_idx = int(np.argmax(fits))
        new_pop.append(pop[elite_idx].copy())
        new_fits.append(fits[elite_idx])

        while len(new_pop) < population_size and trial_idx < budget:
            tournament_a = rng.choice(population_size, size=tournament_size, replace=False)
            tournament_b = rng.choice(population_size, size=tournament_size, replace=False)
            parent_a = pop[tournament_a[int(np.argmax(fits[tournament_a]))]]
            parent_b = pop[tournament_b[int(np.argmax(fits[tournament_b]))]]

            if rng.uniform() < crossover_prob:
                mask = rng.uniform(size=8) < 0.5
                child = np.where(mask, parent_a, parent_b)
            else:
                child = parent_a.copy()

            mut_mask = rng.uniform(size=8) < mutation_prob
            child = child + mut_mask * rng.normal(0.0, mutation_sigma, size=8)
            child = np.clip(child, 0.0, 1.0)

            child_fit = eval_one(child)
            new_pop.append(child)
            new_fits.append(child_fit)

        pop = np.asarray(new_pop)
        fits = np.asarray(new_fits)

    best_idx = int(np.argmax(fits))
    best_x = pop[best_idx]
    best_fitness = float(fits[best_idx])
    best_params = decode(best_x)
    return best_params, best_fitness, history


def reeval_at_offset(
    b, best_params: dict, n_seeds: int, base_seed: int, sigma: float
) -> tuple[float, list[float]]:
    samples = [query_lcbench(b, best_params, base_seed + k, sigma) for k in range(n_seeds)]
    return float(np.mean(samples)), samples


def git_sha() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


SUPPORTED_OPTIMISERS = ("bayesian_opt", "random_search", "cma_es", "ga")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--budget", type=int, default=50)
    parser.add_argument("--instance", default="167190")
    parser.add_argument("--optimiser", default="bayesian_opt", choices=SUPPORTED_OPTIMISERS)
    parser.add_argument("--sigma-search", type=float, default=0.02)
    parser.add_argument("--sigma-reeval", type=float, default=0.02)
    parser.add_argument("--reeval-offset-a", type=int, default=10_000)
    parser.add_argument("--reeval-offset-b", type=int, default=20_000)
    parser.add_argument("--reeval-seeds", type=int, default=3)
    parser.add_argument("--output-dir", default="tmp/phase1-full")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cell_label = f"yahpo_lcbench_{args.instance}_{args.optimiser}"
    out_dir = Path(args.output_dir) / cell_label / f"seed_{args.seed:04d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.json"
    if results_path.exists() and not args.force:
        print(f"SKIP: {results_path} exists")
        return

    started_at = datetime.now(timezone.utc).isoformat()
    t0 = time.time()

    b = benchmark_set.BenchmarkSet("lcbench")
    b.set_instance(args.instance)

    if args.optimiser == "bayesian_opt":
        sampler = optuna.samplers.TPESampler(seed=args.seed)
        best_params, best_fitness, history = run_optuna(
            sampler, b, args.seed, args.budget, args.sigma_search
        )
    elif args.optimiser == "random_search":
        sampler = optuna.samplers.RandomSampler(seed=args.seed)
        best_params, best_fitness, history = run_optuna(
            sampler, b, args.seed, args.budget, args.sigma_search
        )
    elif args.optimiser == "cma_es":
        sampler = optuna.samplers.CmaEsSampler(seed=args.seed)
        best_params, best_fitness, history = run_optuna(
            sampler, b, args.seed, args.budget, args.sigma_search
        )
    elif args.optimiser == "ga":
        best_params, best_fitness, history = run_ga(b, args.seed, args.budget, args.sigma_search)
    else:
        raise ValueError(f"Unsupported optimiser: {args.optimiser}")

    base_a = (args.seed * 100_000) + args.reeval_offset_a
    base_b = (args.seed * 100_000) + args.reeval_offset_b
    fit_a, samples_a = reeval_at_offset(
        b, best_params, args.reeval_seeds, base_a, args.sigma_reeval
    )
    fit_b, samples_b = reeval_at_offset(
        b, best_params, args.reeval_seeds, base_b, args.sigma_reeval
    )
    wall = time.time() - t0
    ended_at = datetime.now(timezone.utc).isoformat()

    method_label = f"{args.optimiser}_yahpo_lcbench"
    common_extra = {
        "instance": args.instance,
        "optimiser": args.optimiser,
        "sigma_search": args.sigma_search,
        "sigma_reeval": args.sigma_reeval,
        "deterministic_surrogate_with_noise_injection": True,
    }
    results = {
        "method": method_label,
        "seed": args.seed,
        "best_chromosome": {"params": best_params, "fitness": [best_fitness]},
        "best_fitness": best_fitness,
        "best_fitness_result": {"val_accuracy_norm": best_fitness},
        "n_evaluations": len(history),
        "wall_time_s": wall,
        "history": history,
        "extra": common_extra,
        "environment": "yahpo_lcbench",
        "started_at": started_at,
        "ended_at": ended_at,
        "hostname": socket.gethostname(),
        "git_sha": git_sha(),
        "args": vars(args),
    }
    results_path.write_text(json.dumps(results, indent=2))

    def reeval_record(offset: int, fit: float, samples: list[float], base: int) -> dict:
        return {
            "method": method_label,
            "seed": args.seed,
            "reeval_seed": base,
            "reeval_offset": offset,
            "orig_fitness": best_fitness,
            "reeval_fitness": fit,
            "gap": best_fitness - fit,
            "reeval_samples": samples,
            "wall_time_s": wall,
            "hostname": socket.gethostname(),
            "reevaluated_at": ended_at,
        }

    (out_dir / "reevaluation.json").write_text(
        json.dumps(reeval_record(args.reeval_offset_a, fit_a, samples_a, base_a), indent=2)
    )
    (out_dir / "reevaluation_b.json").write_text(
        json.dumps(reeval_record(args.reeval_offset_b, fit_b, samples_b, base_b), indent=2)
    )

    print(
        f"DONE: {args.optimiser:14s} instance={args.instance} seed={args.seed} "
        f"best={best_fitness:.4f} "
        f"gap_a={best_fitness - fit_a:+.4f} gap_b={best_fitness - fit_b:+.4f} "
        f"wall={wall:.1f}s n_evals={len(history)}"
    )


if __name__ == "__main__":
    main()
