"""9. Telco Customer Churn (OpenML ID: 42178 - benchmark clássico de churn)."""
import pandas as pd
from sklearn.datasets import fetch_openml

NAME = "09_openml_telco_churn"


def load() -> pd.DataFrame:
    data = fetch_openml(data_id=42178, as_frame=True, parser="auto")
    df = data.frame.copy()
    df["target"] = (df["Churn"] == "Yes").astype(int)
    # vem como texto (com " " nos clientes novos); converte para número
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df.drop(columns=["Churn", "customerID"], errors="ignore")


if __name__ == "__main__":
    from utils import save_clean_df
    save_clean_df(load(), NAME)
