"""Hyperparameter tuning done only inside the training data of each outer fold.

- ElbowKNN: chooses the k of the KNN by the elbow method, applied to the
  error (1 - accuracy) x k curve obtained by inner cross-validation.
- get_tuned_models: KNN by the elbow and random search (RandomizedSearchCV)
  for the other models (including the SVM), optimizing F1.

Since all the tuning happens in fit, the outer evaluation of run_experiments.py
stays leak-free: the test data of each fold is never seen while the
hyperparameters are chosen (nested cross-validation).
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
    """Elbow method (Kneedle): point of the curve farthest from the line that
    joins the first and the last points.

    If the curve does not go down (final error >= initial error), there is no
    elbow and the k with the lowest error is used.
    """
    ks, errors = np.asarray(ks, dtype=float), np.asarray(errors, dtype=float)
    if len(ks) < 3 or errors[-1] >= errors[0] or np.ptp(errors) == 0:
        return int(ks[np.argmin(errors)])
    x = (ks - ks[0]) / (ks[-1] - ks[0])
    y = (errors - errors.min()) / np.ptp(errors)
    line = y[0] + (y[-1] - y[0]) * x
    return int(ks[np.argmax(line - y)])


class ElbowKNN(ClassifierMixin, BaseEstimator):
    """KNN whose k is chosen by the elbow method.

    Parameters
    ----------
    k_max : int
        Largest k tested (odd values only, from 1 to k_max).
    cv : int
        Inner folds used to estimate the error of each k.
    weights : {"uniform", "distance"}
    n_jobs : int
    random_state : int or None

    Attributes after fit
    --------------------
    k_values_, errors_ : ndarray, error curve used by the elbow.
    n_neighbors_ : int, chosen k.
    knn_ : final KNeighborsClassifier.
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
        # k cannot exceed the size of the inner training data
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
    """Tuned versions of the models of models.get_models (same names).

    n_iter : combinations tested in the search of LogReg, MLP, SVM and DNN.
    evolve_iter : combinations tested for EvolveDTree (each one runs a GA).
    """
    rs = random_state
    ga = dict(population_size=10, n_generations=5) if quick else {}
    if quick:
        n_iter, evolve_iter = 3, 2
    return {
        # The GA already chooses max_depth and min_samples_leaf; the search tunes
        # the parameters of the hybrid itself. The search is sequential because
        # the GA already uses all the cores.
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
