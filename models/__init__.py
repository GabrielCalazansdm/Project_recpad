"""Registry of the compared models.

The hyperparameters are fixed (no search) and equal on every dataset, so that the
comparison by the Friedman test is made under the same conditions. The tuned
versions are in models/tuning.py.
"""
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from .evolve_dtree import EvolveDTree
from .preprocessing import REDUCTIONS, build_preprocessor, build_reduction_steps
from .tuning import ElbowKNN, get_tuned_models


def get_models(random_state: int = 42, n_jobs: int = 1, quick: bool = False) -> dict:
    """Returns {name: estimator}. quick=True uses a small GA, only for tests."""
    ga = dict(population_size=10, n_generations=5) if quick else {}
    return {
        # Hybrid: K-means + genetic algorithm + decision tree
        "EvolveDTree": EvolveDTree(random_state=random_state, n_jobs=n_jobs, **ga),

        # Shallow MLP: 1 hidden layer, classic configuration
        "MLP": MLPClassifier(hidden_layer_sizes=(100,), activation="relu",
                             max_iter=500, random_state=random_state),

        "KNN": KNeighborsClassifier(n_neighbors=5),

        "LogReg": LogisticRegression(max_iter=2000),

        # SVM with RBF kernel. Without probability=True (avoids the internal
        # calibration, expensive on large datasets); the AUCs use decision_function.
        "SVM": SVC(kernel="rbf", C=1.0, gamma="scale", random_state=random_state),

        # DNN: deep network (3 hidden layers), L2 regularization,
        # mini-batches and early stopping on a validation split
        "DNN": MLPClassifier(hidden_layer_sizes=(256, 128, 64), activation="relu",
                             solver="adam", alpha=1e-3, batch_size=128,
                             learning_rate_init=1e-3, early_stopping=True,
                             validation_fraction=0.1, n_iter_no_change=15,
                             max_iter=300, random_state=random_state),
    }


__all__ = ["REDUCTIONS", "ElbowKNN", "EvolveDTree", "build_preprocessor",
           "build_reduction_steps", "get_models",
           "get_tuned_models"]
