"""Roda validação cruzada estratificada de todos os modelos nas bases geradas.

Pré-requisito: rodar `python main.py` para gerar os CSVs em datasets_evasao/.

Uso:
    python run_experiments.py                       # tudo, 10 partições
    python run_experiments.py --models EvolveDTree KNN
    python run_experiments.py --datasets 01 03      # bases cujo nome começa com 01 ou 03
    python run_experiments.py --n-jobs -1           # GA do EvolveDTree em paralelo
    python run_experiments.py --quick --folds 3     # teste rápido
    python run_experiments.py --tuned --n-jobs -1   # modelos com ajuste de hiperparâmetros

Com --tuned, os hiperparâmetros são escolhidos dentro do treino de cada
partição (KNN pelo método do cotovelo; demais por busca aleatória) e as saídas
vão para results_tuned/.

Saídas em results/ (ou results_tuned/ com --tuned):
    folds.csv          uma linha por base x modelo x partição (é retomado se interrompido)
    summary.csv        média e desvio padrão por base x modelo
    matrix_<métrica>.csv  bases nas linhas, modelos nas colunas (entrada do Friedman)
    models/<base>/<modelo>_fold<NN>.joblib  pipeline treinado (pré-processamento + modelo)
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

from models import build_preprocessor, get_models, get_tuned_models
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
    """Pontuação da classe positiva para as AUCs: probabilidade quando o modelo
    a fornece, senão decision_function (ex.: SVM sem probability=True)."""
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
    """Salva o pipeline treinado; carregue com joblib.load(caminho)."""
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
    print("\nF1 médio (bases x modelos):")
    print(df.pivot_table(index="dataset", columns="model", values="f1").round(3).to_string())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*", help="subconjunto de modelos")
    parser.add_argument("--datasets", nargs="*", help="prefixos dos nomes das bases")
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--quick", action="store_true", help="GA reduzido para testes")
    parser.add_argument("--tuned", action="store_true",
                        help="ajusta hiperparâmetros dentro de cada partição")
    parser.add_argument("--n-iter", type=int, default=20,
                        help="combinações da busca aleatória (LogReg, MLP, DNN)")
    parser.add_argument("--evolve-iter", type=int, default=6,
                        help="combinações da busca do EvolveDTree")
    parser.add_argument("--results-dir", help="padrão: results/ ou results_tuned/")
    args = parser.parse_args()

    results_dir = args.results_dir or ("results_tuned" if args.tuned else "results")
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
            raise SystemExit(f"Modelos desconhecidos: {unknown}. Opções: {list(models)}")
        models = {k: v for k, v in models.items() if k in args.models}

    files = sorted(glob.glob(os.path.join(OUTPUT_DIR, "*.csv")))
    if args.datasets:
        files = [f for f in files
                 if any(os.path.basename(f).startswith(p) for p in args.datasets)]
    if not files:
        raise SystemExit(f"Nenhuma base encontrada em {OUTPUT_DIR}/. Rode main.py antes.")

    for path in files:
        name = os.path.splitext(os.path.basename(path))[0]
        df = pd.read_csv(path)
        y = df.pop("target").to_numpy()
        X = df
        skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
        splits = list(skf.split(X, y))
        print(f"\n=== {name}: {X.shape[0]} linhas, {X.shape[1]} atributos")

        for model_name, model in models.items():
            for fold, (tr, te) in enumerate(splits):
                if (name, model_name, fold) in done:
                    continue
                pipe = Pipeline([("prep", build_preprocessor()), ("model", clone(model))])
                t0 = time.perf_counter()
                pipe.fit(X.iloc[tr], y[tr])
                fit_time = time.perf_counter() - t0
                save_model(pipe, results_dir, name, model_name, fold)
                y_pred = pipe.predict(X.iloc[te])
                y_score = scores(pipe, X.iloc[te])

                row = {"dataset": name, "model": model_name, "fold": fold,
                       **compute_metrics(y[te], y_pred, y_score),
                       "fit_time_s": round(fit_time, 3)}
                # colunas sempre presentes, para o CSV manter o mesmo cabeçalho
                fitted = pipe.named_steps["model"]
                inner = getattr(fitted, "best_estimator_", fitted)
                row["n_features_selected"] = getattr(inner, "n_features_selected_", np.nan)
                row["n_features_total"] = getattr(inner, "n_features_in_", np.nan)
                if args.tuned:
                    params = {k: _jsonable(v) for k, v in fitted.best_params_.items()}
                    row["best_params"] = json.dumps(params, sort_keys=True)
                append_row(folds_path, row)
                print(f"  {model_name:<12} fold {fold:02d} | F1={row['f1']:.3f} "
                      f"| AUC-PR={row['auc_pr']:.3f} | {fit_time:.1f}s")

    summarize(folds_path, results_dir)


if __name__ == "__main__":
    main()
