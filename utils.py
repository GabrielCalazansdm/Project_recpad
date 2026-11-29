"""Functions and settings shared by the datasets."""
import os

import pandas as pd

OUTPUT_DIR = "datasets_evasao"


def save_clean_df(df: pd.DataFrame, name: str) -> str:
    """Saves the standardized DataFrame as CSV and prints a summary."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, f"{name}.csv")
    df.to_csv(path, index=False)
    pos_rate = df["target"].mean() * 100
    print(f"[OK] {name}: {df.shape[0]} rows x {df.shape[1]} columns | "
          f"Class 1 (dropout): {pos_rate:.1f}%")
    return path


def first_csv(folder: str) -> str:
    """Returns the path of the first .csv found in a folder."""
    csvs = sorted(f for f in os.listdir(folder) if f.endswith(".csv"))
    if not csvs:
        raise FileNotFoundError(f"No .csv found in {folder}")
    return os.path.join(folder, csvs[0])
