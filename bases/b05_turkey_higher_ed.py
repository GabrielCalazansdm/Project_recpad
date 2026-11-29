"""5. Higher Education Students Performance Evaluation (UCI ID: 856)."""
import pandas as pd
from ucimlrepo import fetch_ucirepo

NAME = "05_uci_turkey_higher_ed"


def load() -> pd.DataFrame:
    uci = fetch_ucirepo(id=856)
    df = pd.concat([uci.data.features, uci.data.targets], axis=1)
    target_col = uci.data.targets.columns[0]
    # Notas baixas (0 = Fail, 1 = DD) -> 1 (Risco de evasão)
    df["target"] = (pd.to_numeric(df[target_col]) <= 1).astype(int)
    return df.drop(columns=[target_col])


if __name__ == "__main__":
    from utils import save_clean_df
    save_clean_df(load(), NAME)
