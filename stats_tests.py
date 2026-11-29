"""Teste de Friedman + pós-teste de Nemenyi sobre os resultados dos experimentos.

Pré-requisito: rodar `python run_experiments.py`, que gera
results/matrix_<métrica>.csv (bases nas linhas, modelos nas colunas).

Uso:
    python stats_tests.py                         # todas as métricas, alpha = 0.05
    python stats_tests.py --metrics f1 auc_pr
    python stats_tests.py --alpha 0.10
    python stats_tests.py --results-dir results --no-plot

Saídas em results/stats/:
    friedman_summary.csv        estatística, p-valor e CD de cada métrica
    ranks_<métrica>.csv         rank de cada modelo em cada base (1 = melhor)
    nemenyi_pvalues_<métrica>.csv  p-valores do Nemenyi entre pares de modelos
    cd_<métrica>.png            diagrama de diferença crítica (Demšar, 2006)

Referência: J. Demšar, "Statistical Comparisons of Classifiers over Multiple
Data Sets", JMLR 7, 2006.
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import f as f_dist
from scipy.stats import friedmanchisquare, studentized_range

METRICS = ["f1", "auc_pr", "roc_auc", "balanced_accuracy", "accuracy"]


def load_matrix(results_dir, metric):
    path = os.path.join(results_dir, f"matrix_{metric}.csv")
    if not os.path.exists(path):
        return None
    matrix = pd.read_csv(path, index_col="dataset")
    incomplete = matrix.index[matrix.isna().any(axis=1)]
    if len(incomplete):
        print(f"[AVISO] {metric}: bases sem todos os modelos foram ignoradas: "
              f"{list(incomplete)}")
        matrix = matrix.drop(index=incomplete)
    return matrix


def friedman(matrix):
    """Friedman (qui-quadrado) e correção de Iman-Davenport (F)."""
    n, k = matrix.shape
    chi2, p_chi2 = friedmanchisquare(*[matrix[c] for c in matrix.columns])
    ff = (n - 1) * chi2 / (n * (k - 1) - chi2) if n * (k - 1) != chi2 else np.inf
    p_ff = f_dist.sf(ff, k - 1, (k - 1) * (n - 1))
    return chi2, p_chi2, ff, p_ff


def nemenyi(avg_ranks, n, alpha):
    """Diferença crítica e matriz de p-valores do Nemenyi."""
    k = len(avg_ranks)
    se = np.sqrt(k * (k + 1) / (6.0 * n))
    q_alpha = studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    cd = q_alpha * se
    r = avg_ranks.to_numpy()
    z = np.abs(r[:, None] - r[None, :]) / se
    p = studentized_range.sf(z * np.sqrt(2), k, np.inf)
    np.fill_diagonal(p, 1.0)
    pvalues = pd.DataFrame(p, index=avg_ranks.index, columns=avg_ranks.index)
    return cd, pvalues


def _cliques(avg_ranks, cd):
    """Grupos maximais de modelos cuja diferença de rank é menor que a CD."""
    names, r = list(avg_ranks.index), avg_ranks.to_numpy()
    groups = []
    for i in range(len(r)):
        j = i
        while j + 1 < len(r) and r[j + 1] - r[i] < cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in groups):
            groups.append((i, j))
    return [(names[a], names[b], r[a], r[b]) for a, b in groups]


def plot_cd(avg_ranks, cd, metric, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    avg_ranks = avg_ranks.sort_values()
    k = len(avg_ranks)
    names, r = list(avg_ranks.index), avg_ranks.to_numpy()
    half = (k + 1) // 2

    fig, ax = plt.subplots(figsize=(8, 1.4 + 0.3 * half))
    ax.set_xlim(0.5, k + 0.5)
    ax.set_ylim(-(half * 0.6 + 0.4), 1.6)
    ax.invert_xaxis()  # rank 1 (melhor) à direita, como em Demšar (2006)
    ax.axis("off")

    ax.hlines(0, 1, k, color="black", lw=1)
    for t in range(1, k + 1):
        ax.vlines(t, 0, 0.12, color="black", lw=1)
        ax.text(t, 0.25, str(t), ha="center", va="bottom", fontsize=9)

    # barra da CD
    ax.hlines(1.2, k, k - cd, color="black", lw=1.5)
    for x in (k, k - cd):
        ax.vlines(x, 1.1, 1.3, color="black", lw=1.5)
    ax.text(k - cd / 2, 1.35, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=9)

    # modelos: melhores à direita, piores à esquerda
    for i, (name, rank) in enumerate(zip(names, r)):
        if i < half:
            y, x_txt, ha = -(i + 1) * 0.6, 0.6, "left"
        else:
            y, x_txt, ha = -(k - i) * 0.6, k + 0.4, "right"
        ax.plot([rank, rank, x_txt], [0, y, y], color="black", lw=0.8)
        ax.text(x_txt + (0.05 if ha == "right" else -0.05), y,
                f"{name} ({rank:.2f})", ha=ha, va="center", fontsize=9)

    # grupos sem diferença significativa
    for g, (_, _, ra, rb) in enumerate(_cliques(avg_ranks, cd)):
        y = -0.25 - 0.15 * g
        ax.hlines(y, ra - 0.03, rb + 0.03, color="black", lw=3)

    ax.set_title(f"Diagrama de diferença crítica — {metric}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", nargs="*", default=METRICS)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    out_dir = os.path.join(args.results_dir, "stats")
    os.makedirs(out_dir, exist_ok=True)
    summary = []

    for metric in args.metrics:
        matrix = load_matrix(args.results_dir, metric)
        if matrix is None:
            print(f"[AVISO] matrix_{metric}.csv não encontrado; rode run_experiments.py.")
            continue
        n, k = matrix.shape
        if k < 3 or n < 2:
            print(f"[AVISO] {metric}: são necessários >= 3 modelos e >= 2 bases "
                  f"(há {k} modelos e {n} bases).")
            continue

        # maior valor da métrica = melhor = rank 1; empates recebem rank médio
        ranks = matrix.rank(axis=1, ascending=False, method="average")
        avg_ranks = ranks.mean().sort_values()
        chi2, p_chi2, ff, p_ff = friedman(matrix)
        cd, pvalues = nemenyi(avg_ranks, n, args.alpha)
        rejected = p_chi2 < args.alpha

        ranks.loc["rank_medio"] = ranks.mean()
        ranks.to_csv(os.path.join(out_dir, f"ranks_{metric}.csv"))
        pvalues.round(4).to_csv(os.path.join(out_dir, f"nemenyi_pvalues_{metric}.csv"))
        summary.append({"metric": metric, "n_datasets": n, "n_models": k,
                        "chi2": chi2, "p_chi2": p_chi2,
                        "iman_davenport_F": ff, "p_F": p_ff,
                        "alpha": args.alpha, "reject_H0": rejected, "cd": cd,
                        "best_model": avg_ranks.index[0]})

        print(f"\n=== {metric} ({n} bases, {k} modelos)")
        print(f"Friedman: chi2 = {chi2:.3f}, p = {p_chi2:.4g} | "
              f"Iman-Davenport: F = {ff:.3f}, p = {p_ff:.4g}")
        print("Ranks médios: " + ", ".join(f"{m} {r:.2f}" for m, r in avg_ranks.items()))
        if rejected:
            print(f"H0 rejeitada (alpha = {args.alpha}). Nemenyi: CD = {cd:.3f}")
            names = list(avg_ranks.index)
            for a in range(k):
                for b in range(a + 1, k):
                    p = pvalues.iloc[a, b]
                    if p < args.alpha:
                        print(f"  {names[a]} > {names[b]}  "
                              f"(dif. rank = {avg_ranks.iloc[b] - avg_ranks.iloc[a]:.2f}, "
                              f"p = {p:.4f})")
        else:
            print(f"H0 não rejeitada (alpha = {args.alpha}): sem diferença "
                  f"significativa entre os modelos; o Nemenyi não se aplica.")

        if not args.no_plot:
            plot_cd(avg_ranks, cd, metric, os.path.join(out_dir, f"cd_{metric}.png"))

    if summary:
        pd.DataFrame(summary).to_csv(os.path.join(out_dir, "friedman_summary.csv"),
                                     index=False)
        print(f"\nResultados salvos em {os.path.abspath(out_dir)}")


if __name__ == "__main__":
    main()
