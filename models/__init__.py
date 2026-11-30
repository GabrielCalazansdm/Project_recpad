"""Registry of the compared models.

get_models returns every model with its best configuration: the full combination
of hyperparameters chosen most often by the tuning (models/tuning.py) over all the
folds and datasets. The hyperparameters are the same on every dataset, so that the
comparison by the Friedman test is made under the same conditions.

Source of each configuration (BEST_PARAMS):
- EvolveDTree, MLP, KNN, LogReg, SVM: tuning on the current 10 datasets
  (results_tuned/; RandomizedSearchCV with 8 combinations, KNN by the elbow on
  1 - balanced accuracy).
- DNN: tuning on the previous datasets (results_old/results_tuned_bases_antigas/),
  since it is left out of the current experiments.

Since these configurations were chosen with the same datasets used in the
evaluation, the results of get_models are slightly optimistic; the unbiased
estimate of the tuned models is the one of get_tuned_models (nested
cross-validation). The library defaults used before are in get_default_models.
"""
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from .evolve_dtree import EvolveDTree
from .preprocessing import REDUCTIONS, build_preprocessor, build_reduction_steps
from .tuning import ElbowKNN, get_tuned_models

# Most chosen full combination of each model in the tuning (folds out of 100)
BEST_PARAMS = {
    # 25/100 folds, 10 datasets
    "EvolveDTree": dict(class_weight="balanced", crossover_rate=0.8,
                        feature_penalty=0.01, n_clusters=10),
    # 45/100 folds, 8 datasets
    "MLP": dict(activation="tanh", alpha=0.05678201970293124,
                hidden_layer_sizes=(100,), learning_rate_init=0.0002310201887845295),
    # 22/100 folds, 5 datasets
    "KNN": dict(metric="manhattan", n_neighbors=1),
    # 31/100 folds, 9 datasets
    "LogReg": dict(C=1.0129197956845732, class_weight="balanced", penalty="l1"),
    # 43/100 folds, 7 datasets
    "SVM": dict(C=56.78201970293127, class_weight="balanced", gamma=0.000533703276260396),
    # 15/100 folds, 7 datasets (previous datasets)
    "DNN": dict(alpha=0.0001329291894316216, batch_size=64,
                hidden_layer_sizes=(512, 256, 128), learning_rate_init=0.001205712628744377),
}


def get_hybrid(random_state: int = 42, n_jobs: int = 1, quick: bool = False,
               default: bool = False) -> EvolveDTree:
    """Hybrid model: K-means + genetic algorithm + decision tree (EvolveDTree).

    default=True returns the configuration of the paper / module defaults;
    quick=True uses a small GA, only for tests.
    """
    ga = dict(population_size=10, n_generations=5) if quick else {}
    params = {} if default else BEST_PARAMS["EvolveDTree"]
    return EvolveDTree(random_state=random_state, n_jobs=n_jobs, **params, **ga)


def get_mlp(random_state: int = 42, default: bool = False) -> MLPClassifier:
    """Shallow MLP: 1 hidden layer."""
    if default:
        return MLPClassifier(hidden_layer_sizes=(100,), activation="relu",
                             max_iter=500, random_state=random_state)
    return MLPClassifier(max_iter=500, random_state=random_state, **BEST_PARAMS["MLP"])


def get_knn(default: bool = False) -> KNeighborsClassifier:
    """K nearest neighbors."""
    if default:
        return KNeighborsClassifier(n_neighbors=5)
    return KNeighborsClassifier(**BEST_PARAMS["KNN"])


def get_lr(default: bool = False) -> LogisticRegression:
    """Logistic regression."""
    if default:
        return LogisticRegression(max_iter=2000)
    return LogisticRegression(solver="liblinear", max_iter=2000, **BEST_PARAMS["LogReg"])


def get_svm(random_state: int = 42, default: bool = False) -> SVC:
    """SVM with RBF kernel. Without probability=True (avoids the internal
    calibration, expensive on large datasets); the AUCs use decision_function."""
    if default:
        return SVC(kernel="rbf", C=1.0, gamma="scale", random_state=random_state)
    return SVC(kernel="rbf", random_state=random_state, **BEST_PARAMS["SVM"])


def get_dnn(random_state: int = 42, default: bool = False) -> MLPClassifier:
    """Deep network with L2 regularization, mini-batches and early stopping.
    Not part of get_models: it is left out of the current experiments."""
    common = dict(activation="relu", solver="adam", early_stopping=True,
                  validation_fraction=0.1, n_iter_no_change=15, max_iter=300,
                  random_state=random_state)
    if default:
        return MLPClassifier(hidden_layer_sizes=(256, 128, 64), alpha=1e-3,
                             batch_size=128, learning_rate_init=1e-3, **common)
    return MLPClassifier(**common, **BEST_PARAMS["DNN"])


def get_models(random_state: int = 42, n_jobs: int = 1, quick: bool = False,
               default: bool = False) -> dict:
    """Returns {name: estimator} with the models of the comparison.

    default=False (the default) uses the best configuration of each model
    (BEST_PARAMS); default=True uses the library defaults / classic
    configurations used before. quick=True uses a small GA, only for tests.
    """
    return {
        "EvolveDTree": get_hybrid(random_state, n_jobs, quick, default),
        "MLP": get_mlp(random_state, default),
        "KNN": get_knn(default),
        "LogReg": get_lr(default),
        "SVM": get_svm(random_state, default),
    }


def get_default_models(random_state: int = 42, n_jobs: int = 1, quick: bool = False) -> dict:
    """The models with the configurations used before BEST_PARAMS
    (results_old/results_default_config/)."""
    return get_models(random_state, n_jobs, quick, default=True)


__all__ = ["BEST_PARAMS", "REDUCTIONS", "ElbowKNN", "EvolveDTree", "build_preprocessor",
           "build_reduction_steps", "get_default_models", "get_dnn", "get_hybrid",
           "get_knn", "get_lr", "get_mlp", "get_models", "get_svm", "get_tuned_models"]
