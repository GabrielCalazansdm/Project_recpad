"""1. Predict Students' Dropout and Academic Success (UCI ID: 697)."""
import pandas as pd
from ucimlrepo import fetch_ucirepo

NAME = "01_uci_higher_ed_dropout"


def load() -> pd.DataFrame:
    uci = fetch_ucirepo(id=697)
    df = pd.concat([uci.data.features, uci.data.targets], axis=1)
    # 'Dropout' -> 1, 'Enrolled'/'Graduate' -> 0
    df["target"] = (df["Target"] == "Dropout").astype(int)
    return df.drop(columns=["Target"])


if __name__ == "__main__":
    from utils import save_clean_df
    save_clean_df(load(), NAME)
