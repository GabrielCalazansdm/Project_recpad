"""Registro dos modelos comparados.

Os hiperparâmetros são fixos (sem busca) e iguais em todas as bases, para que
a comparação pelo teste de Friedman seja feita nas mesmas condições.
"""
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from .evolve_dtree import EvolveDTree
from .preprocessing import build_preprocessor
from .tuning import ElbowKNN, get_tuned_models


def get_models(random_state: int = 42, n_jobs: int = 1, quick: bool = False) -> dict:
    """Retorna {nome: estimador}. quick=True usa um GA pequeno, só para testes."""
    ga = dict(population_size=10, n_generations=5) if quick else {}
    return {
        # Híbrido: K-means + algoritmo genético + árvore de decisão
        "EvolveDTree": EvolveDTree(random_state=random_state, n_jobs=n_jobs, **ga),

        # MLP rasa: 1 camada oculta, configuração clássica
        "MLP": MLPClassifier(hidden_layer_sizes=(100,), activation="relu",
                             max_iter=500, random_state=random_state),

        "KNN": KNeighborsClassifier(n_neighbors=5),

        "LogReg": LogisticRegression(max_iter=2000),

        # SVM com kernel RBF. Sem probability=True (evita a calibração interna,
        # cara em bases grandes); as AUCs usam a pontuação de decision_function.
        "SVM": SVC(kernel="rbf", C=1.0, gamma="scale", random_state=random_state),

        # DNN: rede profunda (3 camadas ocultas), regularização L2,
        # mini-batches e parada antecipada por validação
        "DNN": MLPClassifier(hidden_layer_sizes=(256, 128, 64), activation="relu",
                             solver="adam", alpha=1e-3, batch_size=128,
                             learning_rate_init=1e-3, early_stopping=True,
                             validation_fraction=0.1, n_iter_no_change=15,
                             max_iter=300, random_state=random_state),
    }


__all__ = ["ElbowKNN", "EvolveDTree", "build_preprocessor", "get_models",
           "get_tuned_models"]
