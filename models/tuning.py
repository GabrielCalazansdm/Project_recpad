"""Ajuste de hiperparâmetros feito só dentro do treino de cada partição externa.

- ElbowKNN: escolhe o k do KNN pelo método do cotovelo, aplicado à curva de
  erro (1 - acurácia) x k obtida por validação cruzada interna.
- get_tuned_models: KNN pelo cotovelo e busca aleatória (RandomizedSearchCV)
  para os demais modelos (inclusive a SVM), otimizando F1.

Como todo o ajuste acontece no fit, a avaliação externa de run_experiments.py
continua sem vazamento: os dados de teste de cada partição nunca são vistos
durante a escolha dos hiperparâmetros (validação cruzada aninhada).
"""
import numpy as np
from scipy.stats import loguniform
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_val_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.utils.validation import check_is_fitted

from .evolve_dtree import EvolveDTree


def find_elbow(ks, errors):
    """Método do cotovelo (Kneedle): ponto da curva mais distante da reta que
    liga o primeiro ao último ponto.

    Se a curva não cai (erro final >= erro inicial), não há cotovelo e o k de
    menor erro é usado.
    """
    ks, errors = np.asarray(ks, dtype=float), np.asarray(errors, dtype=float)
    if len(ks) < 3 or errors[-1] >= errors[0] or np.ptp(errors) == 0:
        return int(ks[np.argmin(errors)])
    x = (ks - ks[0]) / (ks[-1] - ks[0])
    y = (errors - errors.min()) / np.ptp(errors)
    line = y[0] + (y[-1] - y[0]) * x
    return int(ks[np.argmax(line - y)])


class ElbowKNN(ClassifierMixin, BaseEstimator):
    """KNN cujo k é escolhido pelo método do cotovelo.

    Parâmetros
    ----------
    k_max : int
        Maior k testado (só ímpares, de 1 até k_max).
    cv : int
        Partições internas usadas para estimar o erro de cada k.
    weights : {"uniform", "distance"}
    n_jobs : int
    random_state : int ou None

    Atributos após o fit
    --------------------
    k_values_, errors_ : ndarray, curva de erro usada no cotovelo.
    n_neighbors_ : int, k escolhido.
    knn_ : KNeighborsClassifier final.
    """

    def __init__(self, k_max=51, cv=5, weights="uniform", n_jobs=1, random_state=None):
        self.k_max = k_max
        self.cv = cv
        self.weights = weights
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        min_class = np.unique(y, return_counts=True)[1].min()
        n_splits = max(2, min(self.cv, min_class))
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        # k não pode passar do tamanho do treino interno
        k_limit = min(self.k_max, int(len(y) * (n_splits - 1) / n_splits) - 1)
        self.k_values_ = np.arange(1, max(k_limit, 1) + 1, 2)
        self.errors_ = np.array([
            1 - cross_val_score(KNeighborsClassifier(n_neighbors=k, weights=self.weights),
                                X, y, cv=cv, scoring="accuracy", n_jobs=self.n_jobs).mean()
            for k in self.k_values_
        ])
        self.n_neighbors_ = find_elbow(self.k_values_, self.errors_)
        self.knn_ = KNeighborsClassifier(n_neighbors=self.n_neighbors_,
                                         weights=self.weights).fit(X, y)
        self.n_features_in_ = self.knn_.n_features_in_
        return self

    @property
    def best_params_(self):
        check_is_fitted(self, "knn_")
        return {"n_neighbors": self.n_neighbors_}

    def predict(self, X):
        check_is_fitted(self, "knn_")
        return self.knn_.predict(X)

    def predict_proba(self, X):
        check_is_fitted(self, "knn_")
        return self.knn_.predict_proba(X)


def _search(estimator, space, n_iter, random_state, n_jobs, inner_folds=3):
    return RandomizedSearchCV(
        estimator, space, n_iter=n_iter, scoring="f1",
        cv=StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=random_state),
        n_jobs=n_jobs, random_state=random_state, refit=True, error_score=np.nan,
    )


def get_tuned_models(random_state=42, n_jobs=1, n_iter=20, evolve_iter=6, quick=False):
    """Versões ajustadas dos modelos de models.get_models (mesmos nomes).

    n_iter : combinações testadas na busca de LogReg, MLP e DNN.
    evolve_iter : combinações testadas no EvolveDTree (cada uma roda um GA).
    """
    rs = random_state
    ga = dict(population_size=10, n_generations=5) if quick else {}
    if quick:
        n_iter, evolve_iter = 3, 2
    return {
        # O GA já escolhe max_depth e min_samples_leaf; a busca ajusta os
        # parâmetros do próprio híbrido. A busca é sequencial porque o GA
        # já usa todos os núcleos.
        "EvolveDTree": _search(
            EvolveDTree(random_state=rs, n_jobs=n_jobs, **ga),
            {"n_clusters": [5, 10, 15, 20],
             "feature_penalty": [0.0, 0.005, 0.01, 0.05],
             "crossover_rate": [0.6, 0.8, 0.9],
             "class_weight": [None, "balanced"]},
            evolve_iter, rs, n_jobs=1),

        "MLP": _search(
            MLPClassifier(max_iter=500, random_state=rs),
            {"hidden_layer_sizes": [(50,), (100,), (200,)],
             "activation": ["relu", "tanh"],
             "alpha": loguniform(1e-5, 1e-1),
             "learning_rate_init": loguniform(1e-4, 1e-2)},
            n_iter, rs, n_jobs),

        "KNN": ElbowKNN(n_jobs=n_jobs, random_state=rs),

        "LogReg": _search(
            LogisticRegression(solver="liblinear", max_iter=2000),
            {"C": loguniform(1e-3, 1e2),
             "penalty": ["l1", "l2"],
             "class_weight": [None, "balanced"]},
            n_iter, rs, n_jobs),

        "SVM": _search(
            SVC(kernel="rbf", random_state=rs),
            {"C": loguniform(1e-2, 1e2),
             "gamma": loguniform(1e-4, 1e0),
             "class_weight": [None, "balanced"]},
            n_iter, rs, n_jobs),

        "DNN": _search(
            MLPClassifier(activation="relu", solver="adam", early_stopping=True,
                          validation_fraction=0.1, n_iter_no_change=15,
                          max_iter=300, random_state=rs),
            {"hidden_layer_sizes": [(128, 64, 32), (256, 128, 64),
                                    (512, 256, 128), (256, 128, 64, 32)],
             "alpha": loguniform(1e-5, 1e-2),
             "learning_rate_init": loguniform(1e-4, 3e-3),
             "batch_size": [64, 128, 256]},
            n_iter, rs, n_jobs),
    }
