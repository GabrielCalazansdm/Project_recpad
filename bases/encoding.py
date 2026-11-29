"""Encoding helpers used by the *_inline functions of the datasets.

All of them take and return a new DataFrame (the original is not changed) and fail
if a value is missing from the mapping, so that no category silently becomes NaN.
Missing values in the input stay missing.
"""
import pandas as pd


def strip_quotes(df: pd.DataFrame) -> pd.DataFrame:
    """Removes the single quotes around texts (OpenML returns "'yes'", "'GP'")."""
    df = df.copy()
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].astype("string").str.strip().str.strip("'")
    return df


def _map_checked(series: pd.Series, mapping: dict) -> pd.Series:
    unknown = set(series.dropna().unique()) - set(mapping)
    if unknown:
        raise ValueError(f"Values without mapping in '{series.name}': {sorted(map(str, unknown))}")
    return series.map(mapping)


def to_binary(df: pd.DataFrame, column: str, positive, negative) -> pd.DataFrame:
    """Two-valued column -> 1 (positive) / 0 (negative)."""
    df = df.copy()
    df[column] = _map_checked(df[column], {positive: 1, negative: 0})
    return df


def to_ordinal(df: pd.DataFrame, column: str, order: list) -> pd.DataFrame:
    """Ordinal column -> 0, 1, 2, ... in the given order (from lowest to highest)."""
    df = df.copy()
    df[column] = _map_checked(df[column], {v: i for i, v in enumerate(order)})
    return df


def one_hot(df: pd.DataFrame, column: str, prefix: str, mapping: dict = None) -> pd.DataFrame:
    """Nominal column -> one 0/1 column per category (the original is removed).

    mapping replaces numeric codes with readable names before the one-hot.
    """
    df = df.copy()
    values = _map_checked(df[column], mapping) if mapping else df[column]
    dummies = pd.get_dummies(values, prefix=prefix, dtype=int)
    return pd.concat([df.drop(columns=[column]), dummies], axis=1)
