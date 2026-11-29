"""7. Students' Adaptability Level in Online Education (Kaggle)."""
import kagglehub
import pandas as pd

from utils import first_csv

NAME = "07_kaggle_online_adaptability"


def load() -> pd.DataFrame:
    path = kagglehub.dataset_download(
        "mdmahmudulhasansuzan/students-adaptability-level-in-online-education"
    )
    df = pd.read_csv(first_csv(path))
    # 'Low' adaptability -> 1 (Risco de abandono online)
    df["target"] = (df["Adaptivity Level"] == "Low").astype(int)
    return df.drop(columns=["Adaptivity Level"])


if __name__ == "__main__":
    from utils import save_clean_df
    save_clean_df(load(), NAME)
