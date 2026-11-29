"""EvolveDTree: árvore de decisão com seleção de atributos por algoritmo genético.

Baseado em Santos et al., "EvolveDTree: Analyzing Student Dropout in
Universities", IWSSIP 2020. O modelo híbrido combina três componentes:

1. K-means (não supervisionado): agrupa os alunos em clusters. Os rótulos
   cluster x classe são usados para estratificar as partições internas, de
   modo que cada partição represente todos os perfis de aluno (a "cluster
   stratified sampling" do artigo).
2. Algoritmo genético (evolutivo): cada indivíduo é uma máscara binária de
   atributos + dois genes de hiperparâmetros da árvore (max_depth e
   min_samples_leaf). O fitness é o F1 médio de uma árvore treinada com esse
   indivíduo nas partições internas, com uma pequena penalidade pelo número
   de atributos.
3. Árvore de decisão (supervisionado): o classificador final, treinado com
   os atributos e hiperparâmetros do melhor indivíduo.

Diferenças em relação ao artigo (para uma comparação justa entre modelos):
- O artigo usa 9 clusters para treino e 1 para teste. Aqui o K-means atua só
  dentro do treino; a avaliação externa é feita pela mesma validação cruzada
  usada por todos os modelos.
- O artigo otimiza a acurácia; aqui o padrão é F1, mais adequado a bases
  desbalanceadas (ajustável em `fitness_metric`).
- O GA é implementado em NumPy, sem depender do DEAP.
"""
import numpy as np
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y


def _score(metric, y_true, y_pred, n_classes):
    if metric == "f1":
        avg = "binary" if n_classes == 2 else "macro"
        return f1_score(y_true, y_pred, average=avg, zero_division=0)
    if metric == "balanced_accuracy":
        return balanced_accuracy_score(y_true, y_pred)
    if metric == "accuracy":
        return accuracy_score(y_true, y_pred)
    raise ValueError(f"fitness_metric desconhecida: {metric}")


def _evaluate_individual(X, y, mask, max_depth, min_samples_leaf, splits,
                         metric, n_classes, seed, class_weight=None):
    """Fitness bruto (sem penalidade) de um indivíduo nas partições internas."""
    scores = []
    for tr, va in splits:
        tree = DecisionTreeClassifier(max_depth=max_depth,
                                      min_samples_leaf=min_samples_leaf,
                                      class_weight=class_weight,
                                      random_state=seed)
        tree.fit(X[tr][:, mask], y[tr])
        scores.append(_score(metric, y[va], tree.predict(X[va][:, mask]), n_classes))
    return float(np.mean(scores))


class EvolveDTree(ClassifierMixin, BaseEstimator):
    """Árvore de decisão evolutiva (K-means + algoritmo genético + árvore).

    Parâmetros
    ----------
    n_clusters : int
        Número de clusters do K-means usados na estratificação interna.
    population_size, n_generations : int
        Tamanho da população e número máximo de gerações do GA.
    crossover_rate : float
        Probabilidade de cruzamento uniforme entre dois pais.
    mutation_rate : float ou None
        Probabilidade de inverter cada bit da máscara. None = 1 / n_atributos.
    hyper_mutation_rate : float
        Probabilidade de sortear um novo valor para cada gene de hiperparâmetro.
    tournament_size : int
        Número de indivíduos em cada torneio de seleção.
    elitism : int
        Quantos melhores indivíduos passam intactos para a próxima geração.
    inner_folds : int
        Partições internas usadas para calcular o fitness.
    fitness_metric : {"f1", "balanced_accuracy", "accuracy"}
    feature_penalty : float
        Penalidade multiplicada pela fração de atributos selecionados.
    max_depth_options, min_samples_leaf_options : tuple
        Valores que os genes de hiperparâmetros podem assumir.
    class_weight : None ou "balanced"
        Peso das classes nas árvores (do GA e final). "balanced" dá mais peso
        à classe minoritária, como em DecisionTreeClassifier.
    patience : int
        Para o GA após esse número de gerações sem melhora.
    n_jobs : int
        Processos para avaliar a população em paralelo (-1 = todos os núcleos).
    random_state : int ou None
    verbose : int
        1 imprime o melhor fitness de cada geração.

    Atributos após o fit
    --------------------
    support_ : ndarray de bool, máscara dos atributos selecionados.
    n_features_selected_ : int
    best_params_ : dict com max_depth e min_samples_leaf escolhidos.
    best_fitness_ : float, fitness (com penalidade) do melhor indivíduo.
    history_ : list de dicts com melhor e média do fitness por geração.
    tree_ : DecisionTreeClassifier final.
    kmeans_ : KMeans usado na estratificação.
    """

    def __init__(self, n_clusters=10, population_size=30, n_generations=25,
                 crossover_rate=0.8, mutation_rate=None, hyper_mutation_rate=0.1,
                 tournament_size=3, elitism=2, inner_folds=3, fitness_metric="f1",
                 feature_penalty=0.01,
                 max_depth_options=(3, 4, 5, 6, 8, 10, 12, None),
                 min_samples_leaf_options=(1, 2, 5, 10, 20, 50),
                 class_weight=None, patience=8, n_jobs=1, random_state=None, verbose=0):
        self.n_clusters = n_clusters
        self.population_size = population_size
        self.n_generations = n_generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.hyper_mutation_rate = hyper_mutation_rate
        self.tournament_size = tournament_size
        self.elitism = elitism
        self.inner_folds = inner_folds
        self.fitness_metric = fitness_metric
        self.feature_penalty = feature_penalty
        self.max_depth_options = max_depth_options
        self.min_samples_leaf_options = min_samples_leaf_options
        self.class_weight = class_weight
        self.patience = patience
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.verbose = verbose

    # ------------------------------------------------------------------ fit
    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.classes_, y_enc = np.unique(y, return_inverse=True)
        n_classes = len(self.classes_)
        self.n_features_in_ = X.shape[1]
        n_feat = self.n_features_in_
        rng = np.random.default_rng(self.random_state)
        seed = None if self.random_state is None else int(self.random_state)

        # 1) K-means -> estratos cluster x classe para as partições internas
        k = max(1, min(self.n_clusters, len(X) // (2 * self.inner_folds)))
        self.kmeans_ = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        strata = self.kmeans_.labels_ * n_classes + y_enc
        counts = np.bincount(strata)
        # estratos pequenos demais caem num estrato só por classe
        strata = np.where(counts[strata] >= self.inner_folds, strata, -1 - y_enc)
        strata = np.unique(strata, return_inverse=True)[1]
        skf = StratifiedKFold(self.inner_folds, shuffle=True, random_state=seed)
        splits = list(skf.split(X, strata))

        # 2) Algoritmo genético
        n_depth = len(self.max_depth_options)
        n_leaf = len(self.min_samples_leaf_options)
        mut_rate = self.mutation_rate if self.mutation_rate is not None else 1.0 / n_feat
        cache = {}

        def decode(ind):
            mask = ind[:n_feat].astype(bool)
            return (mask, self.max_depth_options[ind[n_feat]],
                    self.min_samples_leaf_options[ind[n_feat + 1]])

        def repair(ind):
            if not ind[:n_feat].any():
                ind[rng.integers(n_feat)] = 1
            return ind

        def evaluate(population):
            pending = [ind for ind in population if ind.tobytes() not in cache]
            # remove duplicados dentro da geração
            unique = {ind.tobytes(): ind for ind in pending}
            if unique:
                raw = Parallel(n_jobs=self.n_jobs)(
                    delayed(_evaluate_individual)(
                        X, y_enc, *decode(ind), splits,
                        self.fitness_metric, n_classes, seed, self.class_weight)
                    for ind in unique.values())
                for key, ind, r in zip(unique.keys(), unique.values(), raw):
                    frac = ind[:n_feat].mean()
                    cache[key] = r - self.feature_penalty * frac
            return np.array([cache[ind.tobytes()] for ind in population])

        def random_individual(all_features=False):
            mask = np.ones(n_feat, int) if all_features else rng.integers(0, 2, n_feat)
            ind = np.concatenate([mask, [rng.integers(n_depth), rng.integers(n_leaf)]])
            return repair(ind)

        def tournament(population, fitness):
            idx = rng.choice(len(population), size=self.tournament_size, replace=False)
            return population[idx[np.argmax(fitness[idx])]]

        def crossover(a, b):
            if rng.random() < self.crossover_rate:
                take_b = rng.random(len(a)) < 0.5
                child = np.where(take_b, b, a)
            else:
                child = a.copy()
            return child

        def mutate(ind):
            ind = ind.copy()
            flip = rng.random(n_feat) < mut_rate
            ind[:n_feat] = np.where(flip, 1 - ind[:n_feat], ind[:n_feat])
            if rng.random() < self.hyper_mutation_rate:
                ind[n_feat] = rng.integers(n_depth)
            if rng.random() < self.hyper_mutation_rate:
                ind[n_feat + 1] = rng.integers(n_leaf)
            return repair(ind)

        pop_size = max(self.population_size, self.tournament_size, self.elitism + 1)
        # população inicial inclui um indivíduo com todos os atributos
        population = [random_individual(all_features=True)]
        population += [random_individual() for _ in range(pop_size - 1)]
        population = np.array(population)

        self.history_ = []
        best_ind, best_fit, stale = None, -np.inf, 0
        for gen in range(self.n_generations):
            fitness = evaluate(population)
            order = np.argsort(fitness)[::-1]
            population, fitness = population[order], fitness[order]
            self.history_.append({"generation": gen,
                                  "best": float(fitness[0]),
                                  "mean": float(fitness.mean()),
                                  "n_features_best": int(population[0][:n_feat].sum())})
            if self.verbose:
                print(f"  [EvolveDTree] geração {gen:02d} | melhor={fitness[0]:.4f} "
                      f"| média={fitness.mean():.4f} "
                      f"| atributos={population[0][:n_feat].sum()}/{n_feat}")

            if fitness[0] > best_fit + 1e-9:
                best_ind, best_fit, stale = population[0].copy(), float(fitness[0]), 0
            else:
                stale += 1
                if stale >= self.patience:
                    break

            if gen == self.n_generations - 1:
                break
            new_pop = [population[i].copy() for i in range(self.elitism)]
            while len(new_pop) < pop_size:
                p1 = tournament(population, fitness)
                p2 = tournament(population, fitness)
                new_pop.append(mutate(crossover(p1, p2)))
            population = np.array(new_pop)

        # 3) Árvore final com o melhor indivíduo
        mask, depth, leaf = decode(best_ind)
        self.support_ = mask
        self.n_features_selected_ = int(mask.sum())
        self.best_params_ = {"max_depth": depth, "min_samples_leaf": leaf}
        self.best_fitness_ = best_fit
        self.tree_ = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf,
                                            class_weight=self.class_weight,
                                            random_state=seed)
        self.tree_.fit(X[:, mask], y_enc)
        return self

    # ------------------------------------------------------------- predição
    def _transform(self, X):
        check_is_fitted(self, "tree_")
        X = check_array(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Esperava {self.n_features_in_} atributos, recebeu {X.shape[1]}")
        return X[:, self.support_]

    def predict(self, X):
        return self.classes_[self.tree_.predict(self._transform(X))]

    def predict_proba(self, X):
        return self.tree_.predict_proba(self._transform(X))
