"""Hyperparameter tuning done only inside the training data of each outer fold.

- ElbowKNN: chooses the k of the KNN by the elbow method, applied to the
  error (1 - balanced accuracy) x k curve obtained by inner cross-validation, and the
  distance metric (euclidean, manhattan, chebyshev or cosine) with the lowest
  error at its elbow.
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
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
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


def _curve(X, y_enc, n_classes, splits, k_values, metric, weights, n_jobs,
           criterion="balanced_accuracy"):
    """Inner cross-validation error of the KNN for every k, averaged over the folds.

    criterion "accuracy" gives 1 - accuracy; "balanced_accuracy" gives
    1 - balanced accuracy (mean recall of the classes), so that mistakes on the
    minority class weigh as much as mistakes on the majority class.

    The neighbors of each validation point are computed once, with the largest
    k, and every smaller k reuses them (same votes as KNeighborsClassifier,
    ties going to the smallest class index).
    """
    if criterion not in ("accuracy", "balanced_accuracy"):
        raise ValueError(f"unknown criterion: {criterion}")
    k_max = int(k_values[-1])
    errors = np.zeros(len(k_values))
    for tr, va in splits:
        nn = NearestNeighbors(n_neighbors=k_max, metric=metric, n_jobs=n_jobs).fit(X[tr])
        dist, idx = nn.kneighbors(X[va])
        labels = y_enc[tr][idx]                                   # (n_va, k_max)
        if weights == "distance":
            w = 1.0 / np.maximum(dist, 1e-12)
            w[dist == 0] = 1e12                                   # exact matches dominate
        else:
            w = np.ones_like(dist)
        onehot = (labels[:, :, None] == np.arange(n_classes)) * w[:, :, None]
        votes = np.cumsum(onehot, axis=1)                         # votes for every k
        y_va = y_enc[va]
        present = np.unique(y_va)
        for j, k in enumerate(k_values):
            pred = votes[:, k - 1, :].argmax(axis=1)
            if criterion == "accuracy":
                score = (pred == y_va).mean()
            else:
                score = np.mean([(pred[y_va == c] == c).mean() for c in present])
            errors[j] += 1 - score
    return errors / len(splits)


class ElbowKNN(ClassifierMixin, BaseEstimator):
    """KNN whose k is chosen by the elbow method and whose distance metric is
    chosen among `metrics`.

    For each metric, the error x k curve is estimated by inner cross-validation
    and its elbow gives a k. The metric with the lowest error at its elbow is kept.
    The error is 1 - balanced accuracy by default (see `criterion`).

    Parameters
    ----------
    k_max : int
        Largest k tested (odd values only, from 1 to k_max).
    cv : int
        Inner folds used to estimate the error of each k.
    metrics : tuple of str
        Distance metrics tested (names accepted by NearestNeighbors), e.g.
        "euclidean", "manhattan", "chebyshev", "cosine".
    criterion : {"balanced_accuracy", "accuracy"}
        Error of the curve: 1 - balanced accuracy (mean recall of the classes,
        better for imbalanced datasets) or 1 - accuracy.
    weights : {"uniform", "distance"}
    n_jobs : int
    random_state : int or None

    Attributes after fit
    --------------------
    k_values_ : ndarray, k values tested.
    curves_ : dict metric -> ndarray, error curve of each metric.
    elbows_ : dict metric -> (k at the elbow, error at the elbow).
    metric_ : str, chosen metric.
    errors_ : ndarray, error curve of the chosen metric.
    n_neighbors_ : int, chosen k.
    knn_ : final KNeighborsClassifier.
    """

    def __init__(self, k_max=51, cv=5, metrics=("euclidean", "manhattan", "chebyshev", "cosine"),
                 criterion="balanced_accuracy", weights="uniform", n_jobs=1, random_state=None):
        self.k_max = k_max
        self.cv = cv
        self.metrics = metrics
        self.criterion = criterion
        self.weights = weights
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.classes_, y_enc = np.unique(np.asarray(y), return_inverse=True)
        min_class = np.bincount(y_enc).min()
        n_splits = max(2, min(self.cv, min_class))
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        splits = list(cv.split(X, y_enc))
        # k cannot exceed the size of the inner training data
        k_limit = min(self.k_max, min(len(tr) for tr, _ in splits))
        self.k_values_ = np.arange(1, max(k_limit, 1) + 1, 2)

        self.curves_, self.elbows_ = {}, {}
        for metric in self.metrics:
            errors = _curve(X, y_enc, len(self.classes_), splits, self.k_values_,
                            metric, self.weights, self.n_jobs, self.criterion)
            k = find_elbow(self.k_values_, errors)
            self.curves_[metric] = errors
            self.elbows_[metric] = (k, float(errors[list(self.k_values_).index(k)]))

        self.metric_ = min(self.elbows_, key=lambda m: self.elbows_[m][1])
        self.n_neighbors_ = self.elbows_[self.metric_][0]
        self.errors_ = self.curves_[self.metric_]
        self.knn_ = KNeighborsClassifier(n_neighbors=self.n_neighbors_, metric=self.metric_,
                                         weights=self.weights).fit(X, y)
        self.n_features_in_ = self.knn_.n_features_in_
        return self

    @property
    def best_params_(self):
        check_is_fitted(self, "knn_")
        return {"n_neighbors": self.n_neighbors_, "metric": self.metric_}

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
