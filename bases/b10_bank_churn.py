"""10. Bank Customer Churn (OpenML ID: 43390 - benchmark clássico de churn)."""
import pandas as pd
from sklearn.datasets import fetch_openml

NAME = "10_openml_bank_churn"


def load() -> pd.DataFrame:
    data = fetch_openml(data_id=43390, as_frame=True, parser="auto")
    df = data.frame.copy()
    target_col = "Exited" if "Exited" in df.columns else df.columns[-1]
    df["target"] = pd.to_numeric(df[target_col]).astype(int)
    return df.drop(
        columns=[target_col, "RowNumber", "CustomerId", "Surname"], errors="ignore"
    )


if __name__ == "__main__":
    from utils import save_clean_df
    save_clean_df(load(), NAME)
