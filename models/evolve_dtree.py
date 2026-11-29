"""EvolveDTree: decision tree with feature selection by a genetic algorithm.

Based on Santos et al., "EvolveDTree: Analyzing Student Dropout in
Universities", IWSSIP 2020. The hybrid model combines three components:

1. K-means (unsupervised): groups the students into clusters. The
   cluster x class labels are used to stratify the inner folds, so that each
   fold represents every student profile (the "cluster stratified sampling"
   of the paper).
2. Genetic algorithm (evolutionary): each individual is a binary feature mask
   + two genes with tree hyperparameters (max_depth and min_samples_leaf).
   The fitness is the mean F1 of a tree trained with that individual on the
   inner folds, with a small penalty for the number of features.
3. Decision tree (supervised): the final classifier, trained with the
   features and hyperparameters of the best individual.

Differences from the paper (for a fair comparison between models):
- The paper uses 9 clusters for training and 1 for testing. Here K-means only
  works inside the training data; the outer evaluation uses the same
  cross-validation as every other model.
- The paper optimizes accuracy; here the default is F1, better suited to
  imbalanced datasets (adjustable with `fitness_metric`).
- The GA is implemented in NumPy, without depending on DEAP.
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
    raise ValueError(f"unknown fitness_metric: {metric}")


def _evaluate_individual(X, y, mask, max_depth, min_samples_leaf, splits,
                         metric, n_classes, seed, class_weight=None):
    """Raw fitness (without penalty) of an individual on the inner folds."""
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
    """Evolutionary decision tree (K-means + genetic algorithm + tree).

    Parameters
    ----------
    n_clusters : int
        Number of K-means clusters used in the inner stratification.
    population_size, n_generations : int
        Population size and maximum number of generations of the GA.
    crossover_rate : float
        Probability of uniform crossover between two parents.
    mutation_rate : float or None
        Probability of flipping each bit of the mask. None = 1 / n_features.
    hyper_mutation_rate : float
        Probability of drawing a new value for each hyperparameter gene.
    tournament_size : int
        Number of individuals in each selection tournament.
    elitism : int
        How many of the best individuals pass unchanged to the next generation.
    inner_folds : int
        Inner folds used to compute the fitness.
    fitness_metric : {"f1", "balanced_accuracy", "accuracy"}
    feature_penalty : float
        Penalty multiplied by the fraction of selected features.
    max_depth_options, min_samples_leaf_options : tuple
        Values the hyperparameter genes can take.
    class_weight : None or "balanced"
        Class weights in the trees (of the GA and the final one). "balanced"
        gives more weight to the minority class, as in DecisionTreeClassifier.
    patience : int
        Stops the GA after this number of generations without improvement.
    n_jobs : int
        Processes used to evaluate the population in parallel (-1 = all cores).
    random_state : int or None
    verbose : int
        1 prints the best fitness of each generation.

    Attributes after fit
    --------------------
    support_ : bool ndarray, mask of the selected features.
    n_features_selected_ : int
    best_params_ : dict with the chosen max_depth and min_samples_leaf.
    best_fitness_ : float, fitness (with penalty) of the best individual.
    history_ : list of dicts with the best and mean fitness per generation.
    tree_ : final DecisionTreeClassifier.
    kmeans_ : KMeans used in the stratification.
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

        # 1) K-means -> cluster x class strata for the inner folds
        k = max(1, min(self.n_clusters, len(X) // (2 * self.inner_folds)))
        self.kmeans_ = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        strata = self.kmeans_.labels_ * n_classes + y_enc
        counts = np.bincount(strata)
        # strata that are too small fall into a single stratum per class
        strata = np.where(counts[strata] >= self.inner_folds, strata, -1 - y_enc)
        strata = np.unique(strata, return_inverse=True)[1]
        skf = StratifiedKFold(self.inner_folds, shuffle=True, random_state=seed)
        splits = list(skf.split(X, strata))

        # 2) Genetic algorithm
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
            # removes duplicates within the generation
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
        # the initial population includes an individual with every feature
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
                print(f"  [EvolveDTree] generation {gen:02d} | best={fitness[0]:.4f} "
                      f"| mean={fitness.mean():.4f} "
                      f"| features={population[0][:n_feat].sum()}/{n_feat}")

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

        # 3) Final tree with the best individual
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

    # ------------------------------------------------------------- prediction
    def _transform(self, X):
        check_is_fitted(self, "tree_")
        X = check_array(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X.shape[1]}")
        return X[:, self.support_]

    def predict(self, X):
        return self.classes_[self.tree_.predict(self._transform(X))]

    def predict_proba(self, X):
        return self.tree_.predict_proba(self._transform(X))
