"""8. Student Dropout Prediction Dataset (Kaggle).

A coluna alvo é detectada automaticamente; o nome escolhido é impresso para
conferência. Se estiver errado, defina TARGET_COL manualmente.
"""
import kagglehub
import pandas as pd

from utils import first_csv

NAME = "08_kaggle_dropout_benchmark"
TARGET_COL = None  # ex.: "Dropout" — deixe None para detecção automática


def load() -> pd.DataFrame:
    path = kagglehub.dataset_download("meharshanali/student-dropout-prediction-dataset")
    df = pd.read_csv(first_csv(path))

    drop_col = TARGET_COL
    if drop_col is None:
        candidates = [c for c in df.columns if "drop" in c.lower() or "target" in c.lower()]
        if not candidates:
            raise ValueError(f"Coluna alvo não encontrada. Colunas: {list(df.columns)}")
        drop_col = candidates[-1]
    print(f"    Base 08: usando '{drop_col}' como coluna alvo")

    if df[drop_col].dtype == object:
        df["target"] = (
            df[drop_col].str.strip().str.lower()
            .isin(["yes", "dropout", "1", "true"]).astype(int)
        )
    else:
        df["target"] = df[drop_col].astype(int)

    if drop_col != "target":
        df = df.drop(columns=[drop_col])
    # identificador do aluno não é atributo
    return df.drop(columns=["Student_ID"], errors="ignore")


if __name__ == "__main__":
    from utils import save_clean_df
    save_clean_df(load(), NAME)
