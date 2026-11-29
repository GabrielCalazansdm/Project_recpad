"""4. Student Performance - Português (UCI ID: 320, via OpenML).

Correção: o notebook original usava o ID 42352 para Português, mas essa é a base
de Matemática (395 alunos). A de Português (649 alunos) é a 42351.
"""
import pandas as pd
from sklearn.datasets import fetch_openml

NAME = "04_uci_student_portuguese"
OPENML_ID = 42351


def load() -> pd.DataFrame:
    data = fetch_openml(data_id=OPENML_ID, as_frame=True, parser="auto")
    df = data.frame.copy()
    df["G3"] = pd.to_numeric(df["G3"])
    df["target"] = (df["G3"] < 10).astype(int)
    return df.drop(columns=["G1", "G2", "G3"])


if __name__ == "__main__":
    from utils import save_clean_df
    save_clean_df(load(), NAME)
