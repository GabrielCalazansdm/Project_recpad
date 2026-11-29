"""Importance analysis of the columns of each dataset (exploratory).

Combines four views:
1. PCA (unsupervised): how many components explain the variance and how much
   each column weighs in the components. Measures redundancy, not relation to the target.
2. Mutual information with the target (supervised, column by column).
3. Permutation importance of a random forest, measured on 25% of the data held
   out for testing (AUC-PR drop when the column is shuffled).
4. How often the EvolveDTree GA kept the column, read from the models saved in
   results/models/ (1 = selected in every fold).

The columns created by the one-hot are summed back into the original column. The
consensus ranking is the mean of the ranks of the supervised views (2, 3 and 4).

Warning: the analysis uses the whole dataset and is meant to understand the data.
To remove columns in the experiments, the selection must happen inside each fold
(as the EvolveDTree GA does), otherwise the evaluation becomes optimistic.

Usage:
    python feature_importance.py                  # all datasets (CSVs from datasets_evasao/)
    python feature_importance.py --datasets 01 08
    python feature_importance.py --fresh 01       # dataset 01 rebuilt by the current preproc

Outputs in results/importance/:
    <dataset>/importance.csv     one row per original column, with the four views
    <dataset>/pca_variance.png   cumulative explained variance
    <dataset>/top_features.png   most important columns by the consensus
    summary.csv                  per dataset: no. of columns, components for 90%/95%, top 5
"""
import argparse
import glob
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from bases import ALL_BASES
from models import build_preprocessor
from utils import OUTPUT_DIR

OUT_DIR = os.path.join("results", "importance")
MODELS_DIR = os.path.join("results", "models")


def original_columns(prep, df):
    """For each transformed column, the name of the original column of df."""
    names = []
    for name, trans, cols in prep.transformers_:
        if name == "remainder" or trans == "drop":
            continue
        cols = list(df.columns[cols]) if not isinstance(cols, list) else cols
        if not cols:   # no column of this type: the transformer is not even fitted
            continue
        if name == "cat":
            onehot = trans.named_steps["onehot"]
            for col, cats in zip(cols, onehot.categories_):
                names += [col] * len(cats)
        else:
            names += list(cols)
    return np.array(names)


def ga_frequency(dataset, n_features):
    """Fraction of the folds in which the GA kept each transformed column."""
    paths = sorted(glob.glob(os.path.join(MODELS_DIR, dataset, "EvolveDTree_fold*.joblib")))
    masks = []
    for p in paths:
        pipe = joblib.load(p)
        model = pipe.named_steps["model"]
        model = getattr(model, "best_estimator_", model)
        if len(model.support_) == n_features:
            masks.append(model.support_.astype(float))
    return (np.mean(masks, axis=0), len(masks)) if masks else (None, 0)


def analyze(name, df, seed):
    y = df.pop("target").to_numpy()
    prep = build_preprocessor()
    X = prep.fit_transform(df)
    owners = original_columns(prep, df)

    # 1) PCA
    pca = PCA(random_state=seed).fit(X)
    cum = np.cumsum(pca.explained_variance_ratio_)
    n90, n95 = int(np.searchsorted(cum, 0.90) + 1), int(np.searchsorted(cum, 0.95) + 1)
    k = n95
    loadings = np.abs(pca.components_[:k]) * pca.explained_variance_ratio_[:k, None]
    pca_score = loadings.sum(axis=0)

    # 2) Mutual information
    mi = mutual_info_classif(X, y, random_state=seed)

    # 3) Permutation with a random forest on held-out data
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y,
                                              random_state=seed)
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=2,
                                class_weight="balanced", random_state=seed).fit(X_tr, y_tr)
    perm = permutation_importance(rf, X_te, y_te, scoring="average_precision",
                                  n_repeats=10, random_state=seed, n_jobs=2).importances_mean

    # 4) Selection by the EvolveDTree GA
    ga, n_models = ga_frequency(name, X.shape[1])

    per_feature = pd.DataFrame({"column": owners, "pca": pca_score, "mutual_info": mi,
                                "permutation": perm})
    agg = {"pca": "sum", "mutual_info": "sum", "permutation": "sum"}
    if ga is not None:
        per_feature["ga_selected"] = ga
        agg["ga_selected"] = "mean"   # mean over the one-hot columns
    table = per_feature.groupby("column", sort=False).agg(agg)
    table.insert(0, "n_encoded", per_feature.groupby("column", sort=False).size())

    supervised = [c for c in ("mutual_info", "permutation", "ga_selected") if c in table]
    table["rank_consensus"] = (table[supervised].rank(ascending=False).mean(axis=1)
                               .rank(method="min"))
    table = table.sort_values("rank_consensus")
    return table, cum, n90, n95, X.shape[1], n_models


def plot(name, table, cum, n95, out):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(np.arange(1, len(cum) + 1), cum, lw=1.5, color="#1f5fa8")
    ax.axhline(0.95, color="#c0392b", ls="--", lw=1)
    ax.axvline(n95, color="#c0392b", ls="--", lw=1)
    ax.annotate(f"{n95} components = 95%", (n95, 0.95), xytext=(6, -16),
                textcoords="offset points", color="#c0392b", fontsize=9)
    ax.set_xlabel("principal components")
    ax.set_ylabel("cumulative explained variance")
    ax.set_title(f"PCA — {name}", fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "pca_variance.png"), dpi=200)
    plt.close(fig)

    top = table.head(20)[::-1]
    cols = [c for c in ("mutual_info", "permutation", "ga_selected") if c in top]
    norm = top[cols] / top[cols].max().replace(0, 1)
    fig, ax = plt.subplots(figsize=(7, 0.3 * len(top) + 1.2))
    h = 0.8 / len(cols)
    colors = {"mutual_info": "#1f5fa8", "permutation": "#e67e22", "ga_selected": "#27ae60"}
    labels = {"mutual_info": "mutual information", "permutation": "permutation (RF)",
              "ga_selected": "selected by the GA"}
    for i, c in enumerate(cols):
        ax.barh(np.arange(len(top)) + i * h - 0.4 + h / 2, norm[c], height=h,
                color=colors[c], label=labels[c])
    ax.set_yticks(np.arange(len(top)))
    ax.set_yticklabels([str(n)[:45] for n in top.index], fontsize=7)
    ax.set_xlabel("importance (normalized by the maximum of each view)", fontsize=8)
    ax.set_title(f"Most important columns (consensus) — {name}", fontsize=10)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "top_features.png"), dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", help="prefixes of the dataset names")
    parser.add_argument("--fresh", nargs="*", default=[],
                        help="prefixes of the datasets to rebuild with the current load()/preproc")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    modules = {b.NAME: b for b in ALL_BASES}
    names = sorted(modules)
    if args.datasets:
        names = [n for n in names if any(n.startswith(p) for p in args.datasets)]
    os.makedirs(OUT_DIR, exist_ok=True)

    summary = []
    for name in names:
        fresh = any(name.startswith(p) for p in args.fresh)
        if fresh:
            df = modules[name].load()
        else:
            path = os.path.join(OUTPUT_DIR, f"{name}.csv")
            if not os.path.exists(path):
                print(f"[WARNING] {path} does not exist; run main.py.")
                continue
            df = pd.read_csv(path)
        table, cum, n90, n95, n_enc, n_models = analyze(name, df, args.seed)
        out = os.path.join(OUT_DIR, name)
        os.makedirs(out, exist_ok=True)
        table.round(5).to_csv(os.path.join(out, "importance.csv"))
        plot(name, table, cum, n95, out)

        ga_note = (f"GA of {n_models} models" if n_models
                   else "no GA (saved models do not match the current columns)")
        print(f"\n=== {name}{' (current preproc)' if fresh else ''}: {len(table)} columns, "
              f"{n_enc} after one-hot | PCA: {n90} comp. = 90%, {n95} = 95% | {ga_note}")
        print(table.head(10).round(3).to_string())
        summary.append({"dataset": name, "n_columns": len(table), "n_encoded": n_enc,
                        "pca_90": n90, "pca_95": n95, "ga_models": n_models,
                        "top5": " | ".join(map(str, table.index[:5]))})

    if summary:
        pd.DataFrame(summary).to_csv(os.path.join(OUT_DIR, "summary.csv"), index=False)
        print(f"\nResults saved in {os.path.abspath(OUT_DIR)}")


if __name__ == "__main__":
    main()
