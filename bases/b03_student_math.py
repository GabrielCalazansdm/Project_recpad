"""3. Student Performance - Matemática (UCI ID: 320, via OpenML).

Correção: o notebook original usava o ID 42351 para Matemática, mas essa é a base
de Português (649 alunos). A de Matemática (395 alunos) é a 42352.
"""
import pandas as pd
from sklearn.datasets import fetch_openml

NAME = "03_uci_student_math"
OPENML_ID = 42352


def load() -> pd.DataFrame:
    data = fetch_openml(data_id=OPENML_ID, as_frame=True, parser="auto")
    df = data.frame.copy()
    df["G3"] = pd.to_numeric(df["G3"])
    df["target"] = (df["G3"] < 10).astype(int)  # Nota < 10 = risco/reprovação
    # Remove notas intermediárias para evitar data leakage
    return df.drop(columns=["G1", "G2", "G3"])


if __name__ == "__main__":
    from utils import save_clean_df
    save_clean_df(load(), NAME)
