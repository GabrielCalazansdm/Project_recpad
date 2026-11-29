"""Runs stratified cross-validation of every model on the generated datasets.

Requirement: run `python main.py` to write the CSVs in datasets_evasao/.

Usage:
    python run_experiments.py                       # everything, 10 folds
    python run_experiments.py --models EvolveDTree KNN
    python run_experiments.py --datasets 01 03      # datasets whose name starts with 01 or 03
    python run_experiments.py --n-jobs -1           # EvolveDTree GA in parallel
    python run_experiments.py --quick --folds 3     # quick test
    python run_experiments.py --tuned --n-jobs -1   # models with hyperparameter tuning
    python run_experiments.py --feature-selection pca      # PCA after the preprocessing
    python run_experiments.py --feature-selection mi+pca   # mutual information, then PCA

With --tuned, the hyperparameters are chosen inside the training data of each
fold (KNN by the elbow method; the others by random search) and the outputs go
to results_tuned/.

With --feature-selection pca / mi / mi+pca, a dimensionality reduction step is
fitted inside each fold between the preprocessing and the model, and the outputs
go to results_<selection>/ (or results_tuned_<selection>/), e.g. results_mi+pca/.

Outputs in results/ (or results_tuned/ with --tuned):
    folds.csv          one row per dataset x model x fold (resumed if interrupted)
    summary.csv        mean and standard deviation per dataset x model
    matrix_<metric>.csv  datasets in the rows, models in the columns (Friedman input)
    models/<dataset>/<model>_fold<NN>.joblib  trained pipeline (preprocessing + model)
"""
import argparse
import glob
import json
import os
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from models import (REDUCTIONS, build_preprocessor, build_reduction_steps, get_models,
                    get_tuned_models)
from utils import OUTPUT_DIR

METRICS = ["f1", "auc_pr", "roc_auc", "balanced_accuracy", "accuracy"]


def compute_metrics(y_true, y_pred, y_score):
    return {
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auc_pr": average_precision_score(y_true, y_score),
        "roc_auc": roc_auc_score(y_true, y_score),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
    }


def scores(pipe, X):
    """Score of the positive class for the AUCs: probability when the model
    provides it, otherwise decision_function (e.g. SVM without probability=True)."""
    if hasattr(pipe, "predict_proba"):
        return pipe.predict_proba(X)[:, 1]
    return pipe.decision_function(X)


def load_done(path):
    if not os.path.exists(path):
        return set()
    done = pd.read_csv(path, usecols=["dataset", "model", "fold"])
    return set(map(tuple, done.itertuples(index=False)))


def append_row(path, row):
    pd.DataFrame([row]).to_csv(path, mode="a", index=False,
                               header=not os.path.exists(path))


def save_model(pipe, results_dir, dataset, model_name, fold):
    """Saves the trained pipeline; load it with joblib.load(path)."""
    folder = os.path.join(results_dir, "models", dataset)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{model_name}_fold{fold:02d}.joblib")
    joblib.dump(pipe, path, compress=3)
    return path


def _jsonable(v):
    if isinstance(v, (np.integer, np.floating)):
        return v.item()
    return v if isinstance(v, (int, float, str, bool, type(None))) else str(v)


def summarize(folds_path, results_dir):
    df = pd.read_csv(folds_path)
    summary = df.groupby(["dataset", "model"])[METRICS + ["fit_time_s"]].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary.reset_index().to_csv(os.path.join(results_dir, "summary.csv"), index=False)
    for metric in METRICS:
        matrix = df.pivot_table(index="dataset", columns="model", values=metric, aggfunc="mean")
        matrix.to_csv(os.path.join(results_dir, f"matrix_{metric}.csv"))
    print("\nMean F1 (datasets x models):")
    print(df.pivot_table(index="dataset", columns="model", values="f1").round(3).to_string())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*", help="subset of the models")
    parser.add_argument("--datasets", nargs="*", help="prefixes of the dataset names")
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--quick", action="store_true", help="small GA for tests")
    parser.add_argument("--tuned", action="store_true",
                        help="tunes the hyperparameters inside each fold")
    parser.add_argument("--n-iter", type=int, default=20,
                        help="combinations of the random search (LogReg, MLP, SVM, DNN)")
    parser.add_argument("--evolve-iter", type=int, default=6,
                        help="combinations of the EvolveDTree search")
    parser.add_argument("--feature-selection", choices=REDUCTIONS, default="none",
                        help="dimensionality reduction between preprocessing and model")
    parser.add_argument("--pca-variance", type=float, default=0.95,
                        help="variance kept by the PCA (0-1)")
    parser.add_argument("--mi-percentile", type=int, default=50,
                        help="%% of columns kept by the mutual information selection")
    parser.add_argument("--results-dir", help="default: results[_tuned][_<selection>]/")
    args = parser.parse_args()

    default_dir = "results_tuned" if args.tuned else "results"
    if args.feature_selection != "none":
        default_dir += f"_{args.feature_selection}"
    results_dir = args.results_dir or default_dir
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    os.makedirs(results_dir, exist_ok=True)
    folds_path = os.path.join(results_dir, "folds.csv")
    done = load_done(folds_path)

    if args.tuned:
        models = get_tuned_models(random_state=args.seed, n_jobs=args.n_jobs,
                                  n_iter=args.n_iter, evolve_iter=args.evolve_iter,
                                  quick=args.quick)
    else:
        models = get_models(random_state=args.seed, n_jobs=args.n_jobs, quick=args.quick)
    if args.models:
        unknown = set(args.models) - set(models)
        if unknown:
            raise SystemExit(f"Unknown models: {unknown}. Options: {list(models)}")
        models = {k: v for k, v in models.items() if k in args.models}

    files = sorted(glob.glob(os.path.join(OUTPUT_DIR, "*.csv")))
    if args.datasets:
        files = [f for f in files
                 if any(os.path.basename(f).startswith(p) for p in args.datasets)]
    if not files:
        raise SystemExit(f"No dataset found in {OUTPUT_DIR}/. Run main.py first.")

    for path in files:
        name = os.path.splitext(os.path.basename(path))[0]
        df = pd.read_csv(path)
        y = df.pop("target").to_numpy()
        X = df
        skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
        splits = list(skf.split(X, y))
        print(f"\n=== {name}: {X.shape[0]} rows, {X.shape[1]} features")

        for model_name, model in models.items():
            for fold, (tr, te) in enumerate(splits):
                if (name, model_name, fold) in done:
                    continue
                reduction = build_reduction_steps(args.feature_selection, args.pca_variance,
                                                  args.mi_percentile, args.seed)
                pipe = Pipeline([("prep", build_preprocessor()), *reduction,
                                 ("model", clone(model))])
                t0 = time.perf_counter()
                pipe.fit(X.iloc[tr], y[tr])
                fit_time = time.perf_counter() - t0
                save_model(pipe, results_dir, name, model_name, fold)
                y_pred = pipe.predict(X.iloc[te])
                y_score = scores(pipe, X.iloc[te])

                row = {"dataset": name, "model": model_name, "fold": fold,
                       **compute_metrics(y[te], y_pred, y_score),
                       "fit_time_s": round(fit_time, 3)}
                # columns always present, so that the CSV keeps the same header
                fitted = pipe.named_steps["model"]
                inner = getattr(fitted, "best_estimator_", fitted)
                row["n_features_selected"] = getattr(inner, "n_features_selected_", np.nan)
                row["n_features_total"] = getattr(inner, "n_features_in_", np.nan)
                if args.feature_selection != "none":
                    # columns after the preprocessing, before the reduction
                    prep_out = len(pipe.named_steps["prep"].get_feature_names_out())
                    row["n_features_before_reduction"] = prep_out
                if args.tuned:
                    params = {k: _jsonable(v) for k, v in fitted.best_params_.items()}
                    row["best_params"] = json.dumps(params, sort_keys=True)
                append_row(folds_path, row)
                print(f"  {model_name:<12} fold {fold:02d} | F1={row['f1']:.3f} "
                      f"| AUC-PR={row['auc_pr']:.3f} | {fit_time:.1f}s")

    summarize(folds_path, results_dir)


if __name__ == "__main__":
    main()
