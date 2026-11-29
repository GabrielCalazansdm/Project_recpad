"""6. xAPI-Edu-Data (Students' Academic Performance - Kaggle)."""
import kagglehub
import pandas as pd

from utils import first_csv

NAME = "06_kaggle_xapi_edu"


def load() -> pd.DataFrame:
    path = kagglehub.dataset_download("aljarah/xAPI-Edu-Data")
    df = pd.read_csv(first_csv(path))
    # 'L' (Low-Level) -> 1 (Risco), 'M'/'H' -> 0
    df["target"] = (df["Class"] == "L").astype(int)
    return df.drop(columns=["Class"])


if __name__ == "__main__":
    from utils import save_clean_df
    save_clean_df(load(), NAME)
