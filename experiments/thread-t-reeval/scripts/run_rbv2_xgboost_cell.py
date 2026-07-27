"""Run a search on YAHPO rbv2_xgboost, then paired-offset reeval the top-1
candidate at two independent seed offsets (3 base seeds each).

Mirrors run_yahpo_cell.py (LCBench) but operates on the rbv2_xgboost benchmark:
XGBoost HPO across 119 OpenML datasets, 17 mixed-type parameters
(float-log, int-log, categorical). Picking 3 representative instances yields
12 cells (3 instances x 4 optimisers) of complementary tabular HPO evidence
beyond LCBench's NN-training-curve substrate.

Optimisers (same as LCBench cell, adapted for mixed parameter types):
    bayesian_opt    Optuna TPESampler
    random_search   Optuna RandomSampler
    cma_es          Optuna CmaEsSampler (relaxes categoricals to int internally)
    ga              tournament-3 GA on a normalised vector encoding

Seed-conditioned Gaussian noise (sigma=0.02 default) is added on top of the
deterministic surrogate, matching the LCBench cell's protocol.

Output schema matches existing exp-1 tmp layout so bootstrap_gap_cis.py reads
it unchanged:
    tmp/phase1-full/yahpo_rbv2_xgboost_<instance>_<optimiser>/seed_<NNNN>/
        results.json + reevaluation.json + reevaluation_b.json

Usage:
    .venv-nb201/bin/python scripts/run_rbv2_xgboost_cell.py \\
        --seed 42 --instance 16 --optimiser bayesian_opt
"""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import optuna
from yahpo_gym import benchmark_set


# Parameter specs: order fixed for GA's [0, 1]^d encoding. We omit task_id
# (handled by set_instance) and repl (replication index, not a hyperparam).
# The encoding maps a [0, 1] value to the parameter's domain; categoricals
# pick the index floor(x * n_choices).
PARAM_SPECS = [
    ("alpha", "float_log", 0.001, 1000.0),
    ("booster", "cat", ("gblinear", "gbtree", "dart")),
    ("lambda", "float_log", 0.001, 1000.0),
    ("nrounds", "int_log", 7, 2981),
    ("num.impute.selected.cpo", "cat", ("impute.mean", "impute.median", "impute.hist")),
    ("subsample", "float_lin", 0.1, 1.0),
    ("trainsize", "float_lin", 0.03, 1.0),
    ("colsample_bylevel", "float_lin", 0.01, 1.0),
    ("colsample_bytree", "float_lin", 0.01, 1.0),
    ("eta", "float_log", 0.001, 1.0),
    ("gamma", "float_log", 5e-5, 7.389),
    ("max_depth", "int_lin", 1, 15),
    ("min_child_weight", "float_log", 2.72, 148.4),
    ("rate_drop", "float_lin", 0.0, 1.0),
    ("skip_drop", "float_lin", 0.0, 1.0),
]

DIM = len(PARAM_SPECS)


_GBTREE_ONLY = ("colsample_bylevel", "colsample_bytree", "eta", "gamma",
                "max_depth", "min_child_weight")
_DART_ONLY = ("rate_drop", "skip_drop")


def _filter_for_booster(params: dict) -> dict:
    """Drop conditionally-inactive params based on booster type.

    rbv2_xgboost has conditional structure:
        gblinear: drops gbtree-only and dart-only params
        gbtree:   drops dart-only params
        dart:     keeps everything
    """
    booster = params.get("booster", "gbtree")
    out = dict(params)
    if booster == "gblinear":
        for k in _GBTREE_ONLY + _DART_ONLY:
            out.pop(k, None)
    elif booster == "gbtree":
        for k in _DART_ONLY:
            out.pop(k, None)
    return out


def query_xgboost(b, params: dict, instance: str, noise_seed: int, sigma: float) -> float:
    """Query the rbv2_xgboost surrogate. Returns accuracy (clipped + noised).

    rbv2_xgboost's primary target is `acc` (classification accuracy, maximise).
    """
    cfg = dict(_filter_for_booster(params), task_id=instance, repl=10)
    raw = b.objective_function(cfg, seed=noise_seed)[0]
    fitness = float(raw["acc"])
    rng = np.random.default_rng(noise_seed)
    return float(np.clip(fitness + rng.normal(0.0, sigma), 0.0, 1.0))


def decode(x: np.ndarray) -> dict:
    """Map a [0, 1]^DIM vector to the rbv2_xgboost parameter dict (used by GA)."""
    params: dict = {}
    for xi, spec in zip(x, PARAM_SPECS):
        xi = float(np.clip(xi, 0.0, 1.0))
        name, kind = spec[0], spec[1]
        if kind == "float_log":
            lo, hi = spec[2], spec[3]
            v = np.exp(np.log(lo) + xi * (np.log(hi) - np.log(lo)))
            params[name] = float(min(hi, max(lo, v)))
        elif kind == "float_lin":
            lo, hi = spec[2], spec[3]
            params[name] = float(min(hi, max(lo, lo + xi * (hi - lo))))
        elif kind == "int_log":
            lo, hi = spec[2], spec[3]
            v = int(round(np.exp(np.log(lo) + xi * (np.log(hi) - np.log(lo)))))
            params[name] = max(int(lo), min(int(hi), v))
        elif kind == "int_lin":
            lo, hi = spec[2], spec[3]
            params[name] = max(int(lo), min(int(hi), int(round(lo + xi * (hi - lo)))))
        elif kind == "cat":
            choices = spec[2]
            idx = min(len(choices) - 1, int(xi * len(choices)))
            params[name] = choices[idx]
    return params


def suggest_optuna(trial: optuna.Trial) -> dict:
    """Optuna parameter suggestion (matches PARAM_SPECS but uses Optuna's API)."""
    return {
        "alpha": trial.suggest_float("alpha", 0.001, 1000.0, log=True),
        "booster": trial.suggest_categorical("booster", ["gblinear", "gbtree", "dart"]),
        "lambda": trial.suggest_float("lambda", 0.001, 1000.0, log=True),
        "nrounds": trial.suggest_int("nrounds", 7, 2981, log=True),
        "num.impute.selected.cpo": trial.suggest_categorical(
            "num.impute.selected.cpo", ["impute.mean", "impute.median", "impute.hist"]
        ),
        "subsample": trial.suggest_float("subsample", 0.1, 1.0),
        "trainsize": trial.suggest_float("trainsize", 0.03, 1.0),
        "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.01, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.01, 1.0),
        "eta": trial.suggest_float("eta", 0.001, 1.0, log=True),
        "gamma": trial.suggest_float("gamma", 5e-5, 7.389, log=True),
        "max_depth": trial.suggest_int("max_depth", 1, 15),
        "min_child_weight": trial.suggest_float("min_child_weight", 2.72, 148.4, log=True),
        "rate_drop": trial.suggest_float("rate_drop", 0.0, 1.0),
        "skip_drop": trial.suggest_float("skip_drop", 0.0, 1.0),
    }


def make_optuna_objective(b, instance: str, search_seed: int, sigma: float, history: list[dict]):
    def objective(trial: optuna.Trial) -> float:
        params = suggest_optuna(trial)
        noise_seed = (search_seed * 100_000) + trial.number
        fitness = query_xgboost(b, params, instance, noise_seed, sigma)
        history.append({"i": trial.number + 1, "fitness": fitness, "params": params})
        return fitness

    return objective


def run_optuna(sampler, b, instance, seed, budget, sigma):
    history: list[dict] = []
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(
        make_optuna_objective(b, instance, seed, sigma, history),
        n_trials=budget,
        show_progress_bar=False,
    )
    return study.best_params, float(study.best_value), history


def run_ga(b, instance, seed, budget, sigma, population_size=10, tournament_size=3,
           crossover_prob=0.7, mutation_prob=0.3, mutation_sigma=0.1):
    """Tournament-3 GA on the [0, 1]^DIM normalised space. Same logic as LCBench cell."""
    rng = np.random.default_rng(seed)
    history: list[dict] = []
    trial_idx = 0

    def eval_one(x: np.ndarray) -> float:
        nonlocal trial_idx
        params = decode(x)
        noise_seed = (seed * 100_000) + trial_idx
        fitness = query_xgboost(b, params, instance, noise_seed, sigma)
        history.append({"i": trial_idx + 1, "fitness": fitness, "params": params})
        trial_idx += 1
        return fitness

    pop = rng.uniform(0.0, 1.0, size=(population_size, DIM))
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
            ta = rng.choice(population_size, size=tournament_size, replace=False)
            tb = rng.choice(population_size, size=tournament_size, replace=False)
            parent_a = pop[ta[int(np.argmax(fits[ta]))]]
            parent_b = pop[tb[int(np.argmax(fits[tb]))]]

            if rng.uniform() < crossover_prob:
                mask = rng.uniform(size=DIM) < 0.5
                child = np.where(mask, parent_a, parent_b)
            else:
                child = parent_a.copy()

            mut_mask = rng.uniform(size=DIM) < mutation_prob
            child = child + mut_mask * rng.normal(0.0, mutation_sigma, size=DIM)
            child = np.clip(child, 0.0, 1.0)

            child_fit = eval_one(child)
            new_pop.append(child)
            new_fits.append(child_fit)

        pop = np.asarray(new_pop)
        fits = np.asarray(new_fits)

    best_idx = int(np.argmax(fits))
    return decode(pop[best_idx]), float(fits[best_idx]), history


def reeval_at_offset(b, instance, best_params, n_seeds, base_seed, sigma):
    samples = [
        query_xgboost(b, best_params, instance, base_seed + k, sigma) for k in range(n_seeds)
    ]
    return float(np.mean(samples)), samples


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


SUPPORTED_OPTIMISERS = ("bayesian_opt", "random_search", "cma_es", "ga")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--budget", type=int, default=50)
    parser.add_argument("--instance", default="16")
    parser.add_argument("--optimiser", default="bayesian_opt", choices=SUPPORTED_OPTIMISERS)
    parser.add_argument("--sigma-search", type=float, default=0.02)
    parser.add_argument("--sigma-reeval", type=float, default=0.02)
    parser.add_argument("--reeval-offset-a", type=int, default=10_000)
    parser.add_argument("--reeval-offset-b", type=int, default=20_000)
    parser.add_argument("--reeval-seeds", type=int, default=3)
    parser.add_argument("--output-dir", default="tmp/rbv2_xgboost")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cell_label = f"yahpo_rbv2_xgboost_{args.instance}_{args.optimiser}"
    out_dir = Path(args.output_dir) / cell_label / f"seed_{args.seed:04d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.json"
    if results_path.exists() and not args.force:
        print(f"SKIP: {results_path} exists")
        return

    started_at = datetime.now(timezone.utc).isoformat()
    t0 = time.time()

    b = benchmark_set.BenchmarkSet("rbv2_xgboost")
    b.set_instance(args.instance)

    if args.optimiser == "bayesian_opt":
        sampler = optuna.samplers.TPESampler(seed=args.seed)
        best_params, best_fitness, history = run_optuna(
            sampler, b, args.instance, args.seed, args.budget, args.sigma_search
        )
    elif args.optimiser == "random_search":
        sampler = optuna.samplers.RandomSampler(seed=args.seed)
        best_params, best_fitness, history = run_optuna(
            sampler, b, args.instance, args.seed, args.budget, args.sigma_search
        )
    elif args.optimiser == "cma_es":
        sampler = optuna.samplers.CmaEsSampler(seed=args.seed)
        best_params, best_fitness, history = run_optuna(
            sampler, b, args.instance, args.seed, args.budget, args.sigma_search
        )
    elif args.optimiser == "ga":
        best_params, best_fitness, history = run_ga(
            b, args.instance, args.seed, args.budget, args.sigma_search
        )
    else:
        raise ValueError(f"Unsupported optimiser: {args.optimiser}")

    base_a = (args.seed * 100_000) + args.reeval_offset_a
    base_b = (args.seed * 100_000) + args.reeval_offset_b
    fit_a, samples_a = reeval_at_offset(
        b, args.instance, best_params, args.reeval_seeds, base_a, args.sigma_reeval
    )
    fit_b, samples_b = reeval_at_offset(
        b, args.instance, best_params, args.reeval_seeds, base_b, args.sigma_reeval
    )
    wall = time.time() - t0
    ended_at = datetime.now(timezone.utc).isoformat()

    method_label = f"{args.optimiser}_yahpo_rbv2_xgboost"
    common_extra = {
        "instance": args.instance,
        "optimiser": args.optimiser,
        "benchmark": "rbv2_xgboost",
        "sigma_search": args.sigma_search,
        "sigma_reeval": args.sigma_reeval,
        "deterministic_surrogate_with_noise_injection": True,
    }
    results = {
        "method": method_label,
        "seed": args.seed,
        "best_chromosome": {"params": best_params, "fitness": [best_fitness]},
        "best_fitness": best_fitness,
        "best_fitness_result": {"score": best_fitness},
        "n_evaluations": len(history),
        "wall_time_s": wall,
        "history": history,
        "extra": common_extra,
        "environment": "yahpo_rbv2_xgboost",
        "started_at": started_at,
        "ended_at": ended_at,
        "hostname": socket.gethostname(),
        "git_sha": git_sha(),
        "args": vars(args),
    }
    results_path.write_text(json.dumps(results, indent=2))

    def reeval_record(offset, fit, samples, base):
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
