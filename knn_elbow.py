"""Elbow method curves of the KNN, one per dataset (figure for the presentation).

For each dataset, applies the same preprocessing as the experiments and computes
the error (1 - balanced accuracy) by cross-validation for k = 1, 3, 5, ..., marking the k
chosen by the elbow.

The figure uses the whole dataset and only illustrates the method. In the
evaluation (`run_experiments.py --tuned`), the elbow is recomputed inside the
training data of each fold, and the chosen k are in results_tuned/folds.csv.

Usage:
    python knn_elbow.py
    python knn_elbow.py --datasets 01 03 --k-max 81

Outputs in results_tuned/elbow/:
    elbow_<dataset>.png   curve of each dataset
    elbow_all.png         all datasets in a grid
    elbow_k.csv           chosen k per dataset
"""
import argparse
import glob
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from models import ElbowKNN, build_preprocessor
from utils import OUTPUT_DIR


def draw(ax, knn, title):
    ax.plot(knn.k_values_, knn.errors_, marker="o", ms=3, lw=1.2, color="#1f5fa8")
    k = knn.n_neighbors_
    err = knn.errors_[list(knn.k_values_).index(k)]
    ax.axvline(k, color="#c0392b", ls="--", lw=1)
    ax.plot([k], [err], marker="o", ms=8, mfc="none", mec="#c0392b", mew=1.5)
    ax.annotate(f"k = {k} ({knn.metric_})", (k, err), xytext=(6, 8), textcoords="offset points",
                color="#c0392b", fontsize=9)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("k (neighbors)", fontsize=8)
    ax.set_ylabel("error (1 − balanced accuracy)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", help="prefixes of the dataset names")
    parser.add_argument("--k-max", type=int, default=51)
    parser.add_argument("--cv", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--out-dir", default=os.path.join("results_tuned", "elbow"))
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(OUTPUT_DIR, "*.csv")))
    if args.datasets:
        files = [f for f in files
                 if any(os.path.basename(f).startswith(p) for p in args.datasets)]
    if not files:
        raise SystemExit(f"No dataset found in {OUTPUT_DIR}/. Run main.py first.")
    os.makedirs(args.out_dir, exist_ok=True)

    fitted, rows = [], []
    for path in files:
        name = os.path.splitext(os.path.basename(path))[0]
        df = pd.read_csv(path)
        y = df.pop("target").to_numpy()
        X = build_preprocessor().fit_transform(df)
        knn = ElbowKNN(k_max=args.k_max, cv=args.cv, n_jobs=args.n_jobs,
                       random_state=args.seed).fit(X, y)
        fitted.append((name, knn))
        rows.append({"dataset": name, "k": knn.n_neighbors_,
                     "error_at_k": knn.errors_[list(knn.k_values_).index(knn.n_neighbors_)],
                     "error_at_k1": knn.errors_[0]})
        print(f"{name}: k = {knn.n_neighbors_}")

        fig, ax = plt.subplots(figsize=(5, 3.2))
        draw(ax, knn, f"Elbow method — {name}")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out_dir, f"elbow_{name}.png"), dpi=200)
        plt.close(fig)

    cols = min(5, len(fitted))
    rows_n = math.ceil(len(fitted) / cols)
    fig, axes = plt.subplots(rows_n, cols, figsize=(3.4 * cols, 2.8 * rows_n), squeeze=False)
    for ax, (name, knn) in zip(axes.flat, fitted):
        draw(ax, knn, name)
    for ax in list(axes.flat)[len(fitted):]:
        ax.axis("off")
    fig.suptitle("KNN — error by k and chosen elbow", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "elbow_all.png"), dpi=200)
    plt.close(fig)

    pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, "elbow_k.csv"), index=False)
    print(f"\nFigures saved in {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
