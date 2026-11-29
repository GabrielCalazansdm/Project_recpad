"""7. Students' Adaptability Level in Online Education (Kaggle).

Description: https://www.kaggle.com/datasets/mdmahmudulhasansuzan/students-adaptability-level-in-online-education
"""
import kagglehub
import pandas as pd

from utils import first_csv
from bases.encoding import to_binary, to_ordinal

NAME = "07_kaggle_online_adaptability"

AGE_ORDER = ["1-5", "6-10", "11-15", "16-20", "21-25", "26-30"]
EDUCATION_ORDER = ["School", "College", "University"]
FINANCIAL_ORDER = ["Poor", "Mid", "Rich"]
NETWORK_ORDER = ["2G", "3G", "4G"]
DURATION_ORDER = ["0", "1-3", "3-6"]


""" Dataset information
    Source: Kaggle, "Students Adaptability Level in Online Education".
    Description: https://www.kaggle.com/datasets/mdmahmudulhasansuzan/students-adaptability-level-in-online-education
    Instances: 1205 students (school, college and university) in Bangladesh, survey
    collected online and offline during 2020-2021. 13 categorical features + Adaptivity
    Level. No missing values.

    Citation: M. M. H. Suzan, N. A. Samrin, A. A. Biswas, M. A. Pramanik (2021). "Students'
    Adaptability Level Prediction in Online Education using Machine Learning Approaches".
    12th International Conference on Computing Communication and Networking Technologies
    (ICCCNT). DOI: 10.1109/ICCCNT51525.2021.9579741

Dataset columns
    Gender -> Boy, Girl
    Age -> age range: 1-5, 6-10, 11-15, 16-20, 21-25, 26-30
    Education Level -> School, College, University
    Institution Type -> Government, Non Government
    IT Student -> studies IT: Yes, No
    Location -> student lives in a town: Yes, No
    Load-shedding -> level of power cuts: Low, High
    Financial Condition -> Poor, Mid, Rich
    Internet Type -> Mobile Data, Wifi
    Network Type -> 2G, 3G, 4G
    Class Duration -> daily class duration in hours: 0, 1-3, 3-6
    Self Lms -> institution has its own learning management system: Yes, No
    Device -> device used in classes: Mobile, Tab, Computer

    Adaptivity Level -> adaptability to online education: Low, Moderate, High
        (removed by preproc after creating the target)
    target -> (created by preproc) 1 if Adaptivity Level == "Low", 0 for Moderate / High

Transformations applied by preproc
    - binary columns -> 0/1: Gender (1 = Girl), Institution Type (1 = Non Government),
      IT Student, Location, Self Lms (1 = Yes), Load-shedding (1 = High),
      Internet Type (1 = Wifi)
    - ordinal columns -> 0, 1, 2, ...: Age (1-5 ... 26-30 -> 0 ... 5), Education Level
      (School 0, College 1, University 2), Financial Condition (Poor 0, Mid 1, Rich 2),
      Network Type (2G 0, 3G 1, 4G 2), Class Duration (0 -> 0, 1-3 -> 1, 3-6 -> 2)
    - Device is nominal: one-hot is done by the model pipeline
    - target = Adaptivity Level == "Low"; Adaptivity Level is removed
"""

def load() -> pd.DataFrame:
    """Downloads the raw dataset and applies preproc."""
    path = kagglehub.dataset_download(
        "mdmahmudulhasansuzan/students-adaptability-level-in-online-education"
    )
    return preproc(pd.read_csv(first_csv(path)))


def binary_columns_inline(df : pd.DataFrame) -> pd.DataFrame:
    # Two-valued columns -> 0/1
    df = to_binary(df, "Gender", "Girl", "Boy")
    df = to_binary(df, "Institution Type", "Non Government", "Government")
    df = to_binary(df, "IT Student", "Yes", "No")
    df = to_binary(df, "Location", "Yes", "No")
    df = to_binary(df, "Load-shedding", "High", "Low")
    df = to_binary(df, "Internet Type", "Wifi", "Mobile Data")
    df = to_binary(df, "Self Lms", "Yes", "No")
    return df

def ordinal_columns_inline(df : pd.DataFrame) -> pd.DataFrame:
    # Ordered categories -> 0, 1, 2, ...
    df = to_ordinal(df, "Age", AGE_ORDER)
    df = to_ordinal(df, "Education Level", EDUCATION_ORDER)
    df = to_ordinal(df, "Financial Condition", FINANCIAL_ORDER)
    df = to_ordinal(df, "Network Type", NETWORK_ORDER)
    df = to_ordinal(df, "Class Duration", DURATION_ORDER)
    return df

def target_inline(df : pd.DataFrame) -> pd.DataFrame:
    # 'Low' adaptability -> 1 (risk of leaving online education)
    df = df.copy()
    df["target"] = (df["Adaptivity Level"] == "Low").astype(int)
    return df.drop(columns=["Adaptivity Level"])

def preproc(df: pd.DataFrame) -> pd.DataFrame:
    """Turns the raw dataset into the standard format (features + 'target' column)."""
    df = df.copy()
    df["Class Duration"] = df["Class Duration"].astype(str)
    df = binary_columns_inline(df)
    df = ordinal_columns_inline(df)
    df = target_inline(df)
    return df


if __name__ == "__main__":
    from utils import save_clean_df
    save_clean_df(load(), NAME)
