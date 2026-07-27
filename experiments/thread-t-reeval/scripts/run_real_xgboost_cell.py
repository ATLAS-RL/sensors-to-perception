"""Run a real-retrain XGBoost search on an OpenML dataset, then paired-offset
reeval the top-1 candidate at two independent seed offsets (3 base seeds each).

Forks run_rbv2_xgboost_cell.py to replace YAHPO's deterministic surrogate +
injected Gaussian noise (sigma=0.02) with end-to-end XGBoost training on the
real OpenML dataset. Train/val variability under train_test_split(random_state=seed)
serves as the natural noise channel; no Gaussian is injected. This anchors
the surrogate calibration: c_{family,real-tabular} computed here is directly
comparable to c_{family,tabular-surrogate} from the surrogate cells.

Optimisers, parameter space, and output schema match run_rbv2_xgboost_cell.py
exactly (15 booster-conditional params, 4 optimisers, identical results.json /
reevaluation.json / reevaluation_b.json layout) so bootstrap_gap_cis.py +
predictive_model.py auto-discover the new cells via PHASES dict registration.

Cell label: yahpo_rbv2_xgboost_real_<instance>_<optimiser>
Output: tmp/real_xgboost/yahpo_rbv2_xgboost_real_<instance>_<optimiser>/seed_<NNNN>/

Usage:
    .venv-yahpo/bin/python scripts/run_real_xgboost_cell.py \\
        --seed 42 --instance 31 --optimiser bayesian_opt
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import optuna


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
    booster = params.get("booster", "gbtree")
    out = dict(params)
    if booster == "gblinear":
        for k in _GBTREE_ONLY + _DART_ONLY:
            out.pop(k, None)
    elif booster == "gbtree":
        for k in _DART_ONLY:
            out.pop(k, None)
    return out


@lru_cache(maxsize=4)
def _load_openml_dataset(dataset_id: int):
    """Fetch OpenML dataset and return (X, y) ready for sklearn. Cached once
    per process so repeated query_xgboost_real calls reuse the same matrices."""
    import openml
    cache_dir = os.environ.get("OPENML_CACHE_DIR", str(Path.home() / "openml_cache"))
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    openml.config.cache_directory = cache_dir
    ds = openml.datasets.get_dataset(int(dataset_id), download_data=True,
                                     download_qualities=False, download_features_meta_data=False)
    X, y, categorical_indicator, _ = ds.get_data(
        dataset_format="dataframe", target=ds.default_target_attribute
    )
    return X, y, categorical_indicator


def query_xgboost_real(params: dict, instance: str, seed: int) -> float:
    """Fit real XGBoost on OpenML dataset; return validation accuracy.

    Noise channel: train_test_split(random_state=seed) plus XGBoost's internal
    random_state=seed. No injected Gaussian: real cross-validation seed
    variability serves as sigma_reeval directly.
    """
    from sklearn.model_selection import train_test_split
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import OrdinalEncoder
    import pandas as pd
    import xgboost as xgb

    X_full, y_full, cat_indicator = _load_openml_dataset(int(instance))

    p = _filter_for_booster(params)

    impute_strategy = p.pop("num.impute.selected.cpo", "impute.median")
    trainsize = float(p.pop("trainsize", 1.0))

    impute_map = {"impute.mean": "mean", "impute.median": "median", "impute.hist": "most_frequent"}
    imp_strategy = impute_map.get(impute_strategy, "median")

    if "alpha" in p:
        p["reg_alpha"] = p.pop("alpha")
    if "lambda" in p:
        p["reg_lambda"] = p.pop("lambda")
    if "nrounds" in p:
        p["n_estimators"] = p.pop("nrounds")
    if "eta" in p:
        p["learning_rate"] = p.pop("eta")

    y_codes, _ = pd.factorize(y_full)
    Xtr_full, Xva, ytr_full, yva = train_test_split(
        X_full, y_codes, test_size=0.2, random_state=seed, stratify=y_codes
    )

    if trainsize < 1.0 and len(Xtr_full) > 50:
        n_classes = len(np.unique(ytr_full))
        max_train = len(Xtr_full) - n_classes
        target_train = min(max_train, max(50, int(len(Xtr_full) * trainsize)))
        if target_train < len(Xtr_full):
            Xtr, _, ytr, _ = train_test_split(
                Xtr_full, ytr_full, train_size=target_train, random_state=seed,
                stratify=ytr_full
            )
        else:
            Xtr, ytr = Xtr_full, ytr_full
    else:
        Xtr, ytr = Xtr_full, ytr_full

    cat_cols = [c for c, is_cat in zip(X_full.columns, cat_indicator) if is_cat]
    if cat_cols:
        ord_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        Xtr = Xtr.copy()
        Xva = Xva.copy()
        Xtr[cat_cols] = ord_enc.fit_transform(Xtr[cat_cols].astype(object))
        Xva[cat_cols] = ord_enc.transform(Xva[cat_cols].astype(object))

    if imp_strategy == "most_frequent":
        imputer = SimpleImputer(strategy="most_frequent")
    else:
        imputer = SimpleImputer(strategy=imp_strategy)
    Xtr_imp = imputer.fit_transform(Xtr)
    Xva_imp = imputer.transform(Xva)

    p.setdefault("verbosity", 0)
    p.setdefault("n_jobs", 1)
    p.setdefault("random_state", seed)
    p.setdefault("eval_metric", "logloss")

    try:
        clf = xgb.XGBClassifier(**p)
        clf.fit(Xtr_imp, ytr)
        score = float(clf.score(Xva_imp, yva))
    except Exception as e:
        print(f"  xgb error (returning 0.5): {type(e).__name__}: {e}", file=sys.stderr)
        return 0.5

    return float(np.clip(score, 0.0, 1.0))


def decode(x: np.ndarray) -> dict:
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


def make_optuna_objective(instance: str, search_seed: int, history: list[dict]):
    def objective(trial: optuna.Trial) -> float:
        params = suggest_optuna(trial)
        eval_seed = (search_seed * 100_000) + trial.number
        fitness = query_xgboost_real(params, instance, eval_seed)
        history.append({"i": trial.number + 1, "fitness": fitness, "params": params})
        return fitness

    return objective


def run_optuna(sampler, instance, seed, budget):
    history: list[dict] = []
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(
        make_optuna_objective(instance, seed, history),
        n_trials=budget,
        show_progress_bar=False,
    )
    return study.best_params, float(study.best_value), history


def run_ga(instance, seed, budget, population_size=10, tournament_size=3,
           crossover_prob=0.7, mutation_prob=0.3, mutation_sigma=0.1):
    rng = np.random.default_rng(seed)
    history: list[dict] = []
    trial_idx = 0

    def eval_one(x: np.ndarray) -> float:
        nonlocal trial_idx
        params = decode(x)
        eval_seed = (seed * 100_000) + trial_idx
        fitness = query_xgboost_real(params, instance, eval_seed)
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


def reeval_at_offset(instance, best_params, n_seeds, base_seed):
    samples = [
        query_xgboost_real(best_params, instance, base_seed + k) for k in range(n_seeds)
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
    parser.add_argument("--instance", default="31",
                        help="OpenML dataset id (default 31 = credit-g / German Credit)")
    parser.add_argument("--optimiser", default="bayesian_opt", choices=SUPPORTED_OPTIMISERS)
    parser.add_argument("--reeval-offset-a", type=int, default=10_000)
    parser.add_argument("--reeval-offset-b", type=int, default=20_000)
    parser.add_argument("--reeval-seeds", type=int, default=3)
    parser.add_argument("--output-dir", default="tmp/real_xgboost")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cell_label = f"yahpo_rbv2_xgboost_real_{args.instance}_{args.optimiser}"
    out_dir = Path(args.output_dir) / cell_label / f"seed_{args.seed:04d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.json"
    if results_path.exists() and not args.force:
        print(f"SKIP: {results_path} exists")
        return

    started_at = datetime.now(timezone.utc).isoformat()
    t0 = time.time()

    if args.optimiser == "bayesian_opt":
        sampler = optuna.samplers.TPESampler(seed=args.seed)
        best_params, best_fitness, history = run_optuna(
            sampler, args.instance, args.seed, args.budget
        )
    elif args.optimiser == "random_search":
        sampler = optuna.samplers.RandomSampler(seed=args.seed)
        best_params, best_fitness, history = run_optuna(
            sampler, args.instance, args.seed, args.budget
        )
    elif args.optimiser == "cma_es":
        sampler = optuna.samplers.CmaEsSampler(seed=args.seed)
        best_params, best_fitness, history = run_optuna(
            sampler, args.instance, args.seed, args.budget
        )
    elif args.optimiser == "ga":
        best_params, best_fitness, history = run_ga(
            args.instance, args.seed, args.budget
        )
    else:
        raise ValueError(f"Unsupported optimiser: {args.optimiser}")

    base_a = (args.seed * 100_000) + args.reeval_offset_a
    base_b = (args.seed * 100_000) + args.reeval_offset_b
    fit_a, samples_a = reeval_at_offset(
        args.instance, best_params, args.reeval_seeds, base_a
    )
    fit_b, samples_b = reeval_at_offset(
        args.instance, best_params, args.reeval_seeds, base_b
    )
    wall = time.time() - t0
    ended_at = datetime.now(timezone.utc).isoformat()

    method_label = f"{args.optimiser}_yahpo_rbv2_xgboost_real"
    common_extra = {
        "instance": args.instance,
        "optimiser": args.optimiser,
        "benchmark": "rbv2_xgboost_real",
        "openml_dataset_id": int(args.instance),
        "deterministic_surrogate_with_noise_injection": False,
        "noise_channel": "train_test_split(random_state=seed) + xgb.random_state=seed",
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
        "environment": "yahpo_rbv2_xgboost_real",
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
