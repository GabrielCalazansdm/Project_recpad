"""Funções e configurações compartilhadas entre as bases."""
import os

import pandas as pd

OUTPUT_DIR = "datasets_evasao"


def save_clean_df(df: pd.DataFrame, name: str) -> str:
    """Salva o DataFrame padronizado em CSV e exibe um resumo."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, f"{name}.csv")
    df.to_csv(path, index=False)
    pos_rate = df["target"].mean() * 100
    print(f"[OK] {name}: {df.shape[0]} linhas x {df.shape[1]} colunas | "
          f"Classe 1 (Evasão): {pos_rate:.1f}%")
    return path


def first_csv(folder: str) -> str:
    """Retorna o caminho do primeiro .csv encontrado em uma pasta."""
    csvs = sorted(f for f in os.listdir(folder) if f.endswith(".csv"))
    if not csvs:
        raise FileNotFoundError(f"Nenhum .csv encontrado em {folder}")
    return os.path.join(folder, csvs[0])
