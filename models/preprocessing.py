"""Preprocessing shared by every model.

- Numeric columns: median imputation + standardization (z-score).
- Text/categorical columns: mode imputation + one-hot.

Optional dimensionality reduction after it (build_reduction_steps):
- "pca": PCA keeping the components that explain `pca_variance` of the variance.
- "mi": keeps the `mi_percentile` % of the columns with the highest mutual
  information with the target (supervised, column by column).
- "mi+pca": mutual information selection first, then PCA on the kept columns.

Everything is built inside the Pipeline, so it is fitted only on the training
data of each fold (no leakage to the test data).
"""
from functools import partial

import numpy as np
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectPercentile, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REDUCTIONS = ("none", "pca", "mi", "mi+pca")


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, make_column_selector(dtype_include=np.number)),
        ("cat", categorical, make_column_selector(dtype_exclude=np.number)),
    ])


def build_reduction_steps(kind: str = "none", pca_variance: float = 0.95,
                          mi_percentile: int = 50, random_state: int = 42) -> list:
    """Pipeline steps [(name, transformer), ...] that go between the
    preprocessor and the model. kind is one of REDUCTIONS."""
    if kind not in REDUCTIONS:
        raise ValueError(f"unknown reduction: {kind}. Options: {REDUCTIONS}")
    steps = []
    if kind in ("mi", "mi+pca"):
        score = partial(mutual_info_classif, random_state=random_state)
        steps.append(("mi", SelectPercentile(score, percentile=mi_percentile)))
    if kind in ("pca", "mi+pca"):
        steps.append(("pca", PCA(n_components=pca_variance, svd_solver="full",
                                 random_state=random_state)))
    return steps
