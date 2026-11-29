"""8. Student Dropout Prediction Dataset (Kaggle).
Description: https://www.kaggle.com/datasets/meharshanali/student-dropout-prediction-dataset

The target column is detected automatically; the chosen name is printed so it can
be checked. If it is wrong, set TARGET_COL by hand.
"""
import kagglehub
import pandas as pd

from utils import first_csv
from bases.encoding import to_binary, to_ordinal

NAME = "08_kaggle_dropout_benchmark"
TARGET_COL = None  # e.g. "Dropout" — leave None for automatic detection

SEMESTER_ORDER = ["Year 1", "Year 2", "Year 3", "Year 4"]
PARENTAL_EDUCATION_ORDER = ["High School", "Bachelor", "Master", "PhD"]


""" Dataset information
    Source: Kaggle, "Student Dropout Prediction Dataset".
    Description: https://www.kaggle.com/datasets/meharshanali/student-dropout-prediction-dataset
    Instances: 10000 students, 17 features + Student_ID + Dropout (23.5% dropout).
    Missing values: Family_Income, Study_Hours_per_Day and Stress_Index (500 each) and
    Parental_Education (511). The page does not give an official data dictionary: the
    descriptions below come from the column names and the observed values.

Dataset columns
    Student_ID -> row identifier (1 to 10000) - removed by preproc
    Age -> student's age in years (17 to 29.6)
    Gender -> Female, Male
    Family_Income -> family income (25000 to 316601; currency not stated)
    Internet_Access -> Yes, No
    Study_Hours_per_Day -> daily study hours (0.5 to 9)
    Attendance_Rate -> attendance rate in % (38 to 100)
    Assignment_Delay_Days -> days of delay in assignments (0 to 8)
    Travel_Time_Minutes -> travel time to the institution in minutes (5 to 75)
    Part_Time_Job -> works part-time: Yes, No
    Scholarship -> has a scholarship: Yes, No
    Stress_Index -> self-reported stress level (1 to 10)
    GPA -> grade point average (0 to 4)
    Semester_GPA -> grade point average of the current semester (0 to 4)
    CGPA -> cumulative grade point average (0 to 4)
    Semester -> year of the program: Year 1, Year 2, Year 3, Year 4
    Department -> Arts, Business, CS, Engineering, Science
    Parental_Education -> High School, Bachelor, Master, PhD

    Dropout -> 1 - dropped out, 0 - did not (renamed to target by preproc)

Transformations applied by preproc
    - Dropout -> target; Student_ID is removed
    - binary columns -> 0/1: Gender (1 = Male), Internet_Access, Part_Time_Job,
      Scholarship (1 = Yes)
    - ordinal columns: Semester (Year 1 ... Year 4 -> 0 ... 3), Parental_Education
      (High School 0, Bachelor 1, Master 2, PhD 3; missing values stay missing)
    - Department is nominal: one-hot is done by the model pipeline
"""

def load() -> pd.DataFrame:
    """Downloads the raw dataset and applies preproc."""
    path = kagglehub.dataset_download("meharshanali/student-dropout-prediction-dataset")
    return preproc(pd.read_csv(first_csv(path)))


def target_inline(df : pd.DataFrame) -> pd.DataFrame:
    # Finds the dropout column (or uses TARGET_COL) and turns it into 'target'
    df = df.copy()
    drop_col = TARGET_COL
    if drop_col is None:
        candidates = [c for c in df.columns if "drop" in c.lower() or "target" in c.lower()]
        if not candidates:
            raise ValueError(f"Target column not found. Columns: {list(df.columns)}")
        drop_col = candidates[-1]
    print(f"    Dataset 08: using '{drop_col}' as the target column")

    if df[drop_col].dtype == object:
        df["target"] = (
            df[drop_col].str.strip().str.lower()
            .isin(["yes", "dropout", "1", "true"]).astype(int)
        )
    else:
        df["target"] = df[drop_col].astype(int)

    if drop_col != "target":
        df = df.drop(columns=[drop_col])
    return df

def identifier_inline(df : pd.DataFrame) -> pd.DataFrame:
    # The student identifier is not a feature
    return df.drop(columns=["Student_ID"], errors="ignore")

def binary_columns_inline(df : pd.DataFrame) -> pd.DataFrame:
    # Two-valued columns -> 0/1
    df = to_binary(df, "Gender", "Male", "Female")
    df = to_binary(df, "Internet_Access", "Yes", "No")
    df = to_binary(df, "Part_Time_Job", "Yes", "No")
    df = to_binary(df, "Scholarship", "Yes", "No")
    return df

def ordinal_columns_inline(df : pd.DataFrame) -> pd.DataFrame:
    # Year of the program (Year 1 ... Year 4 -> 0 ... 3) and parents' education
    # (High School 0 ... PhD 3); missing values stay NaN
    df = to_ordinal(df, "Semester", SEMESTER_ORDER)
    df = to_ordinal(df, "Parental_Education", PARENTAL_EDUCATION_ORDER)
    return df

def preproc(df: pd.DataFrame) -> pd.DataFrame:
    """Turns the raw dataset into the standard format (features + 'target' column)."""
    df = df.copy()
    df = target_inline(df)
    df = identifier_inline(df)
    df = binary_columns_inline(df)
    df = ordinal_columns_inline(df)
    return df


if __name__ == "__main__":
    from utils import save_clean_df
    save_clean_df(load(), NAME)
