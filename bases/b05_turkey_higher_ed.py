"""5. Higher Education Students Performance Evaluation (UCI ID: 856).

Description: https://archive.ics.uci.edu/dataset/856/higher+education+students+performance+evaluation
"""
import pandas as pd
from ucimlrepo import fetch_ucirepo
from bases.encoding import one_hot, to_binary

NAME = "05_uci_turkey_higher_ed"
TARGET_COL = "OUTPUT Grade"

# Columns coded 1 = yes / 2 = no
YES_NO_COLUMNS = [
    "Additional work",
    "Regular artistic or sports activity",
    "Do you have a partner",
    "Attendance to the seminars/conferences related to the department",
]

# Nominal columns coded as integers -> one-hot with readable names
NOMINAL_MAPPINGS = {
    "Sex": ("Sex", {1: "female", 2: "male"}),
    "Graduated high-school type": ("HS_type", {1: "private", 2: "state", 3: "other"}),
    "Transportation to the university": (
        "Transport", {1: "bus", 2: "private car/taxi", 3: "bicycle", 4: "other"}),
    "Accomodation type in Cyprus": (
        "Accomodation", {1: "rental", 2: "dormitory", 3: "with family", 4: "other"}),
    "Parental status": (
        "Parental_status", {1: "married", 2: "divorced", 3: "died - one of them or both"}),
    "Mother's occupation": ("Mother_occ", {
        1: "retired", 2: "housewife", 3: "government officer",
        4: "private sector employee", 5: "self-employment", 6: "other"}),
    "Father's occupation": ("Father_occ", {
        1: "retired", 2: "housewife", 3: "government officer",
        4: "private sector employee", 5: "self-employment", 6: "other"}),
    "Impact of your projects/activities on your success": (
        "Projects_impact", {1: "positive", 2: "negative", 3: "neutral"}),
    "Preparation to midterm exams 1": (
        "Midterm_prep1", {1: "alone", 2: "with friends", 3: "not applicable"}),
    "Preparation to midterm exams 2": ("Midterm_prep2", {
        1: "closest date to the exam", 2: "regularly during the semester", 3: "never"}),
    "Flip-classroom": ("Flip_classroom", {1: "not useful", 2: "useful", 3: "not applicable"}),
}


""" Dataset information
    Source: UCI Machine Learning Repository, ID 856 (CC BY 4.0).
    Description: https://archive.ics.uci.edu/dataset/856/higher+education+students+performance+evaluation
    Instances: 145 students of the Faculty of Engineering and the Faculty of Educational
    Sciences (Cyprus, 2019), 31 features + OUTPUT Grade. Answers to a survey: questions
    1-10 are personal, 11-16 are about the family, the others about education habits.
    All features are coded as integers.

Dataset columns
    Student Age -> 1: 18-21, 2: 22-25, 3: above 26
    Sex -> 1: female, 2: male
    Graduated high-school type -> 1: private, 2: state, 3: other
    Scholarship type -> 1: none, 2: 25%, 3: 50%, 4: 75%, 5: full
    Additional work -> 1: yes, 2: no
    Regular artistic or sports activity -> 1: yes, 2: no
    Do you have a partner -> 1: yes, 2: no
    Total salary if available -> 1: USD 135-200, 2: USD 201-270, 3: USD 271-340,
        4: USD 341-410, 5: above 410
    Transportation to the university -> 1: bus, 2: private car/taxi, 3: bicycle, 4: other
    Accomodation type in Cyprus -> 1: rental, 2: dormitory, 3: with family, 4: other

    Mother's education / Father's education ->
        1: primary school, 2: secondary school, 3: high school, 4: university,
        5: MSc., 6: Ph.D.
    Number of sisters/brothers (if available) -> 1: 1, 2: 2, 3: 3, 4: 4, 5: 5 or above
    Parental status -> 1: married, 2: divorced, 3: died - one of them or both
    Mother's occupation / Father's occupation ->
        1: retired, 2: housewife, 3: government officer, 4: private sector employee,
        5: self-employment, 6: other

    Weekly study hours -> 1: none, 2: <5 hours, 3: 6-10 hours, 4: 11-20 hours,
        5: more than 20 hours
    Reading frequency (non-scientific books/journals) -> 1: none, 2: sometimes, 3: often
    Reading frequency (scientific books/journals) -> 1: none, 2: sometimes, 3: often
    Attendance to the seminars/conferences related to the department -> 1: yes, 2: no
    Impact of your projects/activities on your success -> 1: positive, 2: negative,
        3: neutral
    Attendance to classes -> 1: always, 2: sometimes, 3: never
    Preparation to midterm exams 1 -> 1: alone, 2: with friends, 3: not applicable
    Preparation to midterm exams 2 -> 1: closest date to the exam, 2: regularly during
        the semester, 3: never
    Taking notes in classes -> 1: never, 2: sometimes, 3: always
    Listening in classes -> 1: never, 2: sometimes, 3: always
    Discussion improves my interest and success in the course -> 1: never, 2: sometimes,
        3: always
    Flip-classroom -> 1: not useful, 2: useful, 3: not applicable
    Cumulative grade point average in the last semester (/4.00) ->
        1: <2.00, 2: 2.00-2.49, 3: 2.50-2.99, 4: 3.00-3.49, 5: above 3.49
    Expected Cumulative grade point average in the graduation (/4.00) ->
        1: <2.00, 2: 2.00-2.49, 3: 2.50-2.99, 4: 3.00-3.49, 5: above 3.49
    Course ID -> course identifier (code, no description in the source)

    OUTPUT Grade -> 0: Fail, 1: DD, 2: DC, 3: CC, 4: CB, 5: BB, 6: BA, 7: AA
        (removed by preproc after creating the target)
    target -> (created by preproc) 1 if OUTPUT Grade <= 1 (Fail or DD), 0 otherwise

"""

def load() -> pd.DataFrame:
    """Downloads the raw dataset and applies preproc."""
    uci = fetch_ucirepo(id=856)
    raw = pd.concat([uci.data.features, uci.data.targets], axis=1)
    return preproc(raw)


def binary_columns_inline(df : pd.DataFrame) -> pd.DataFrame:
    # 1 = yes / 2 = no -> 1 / 0 (Sex is one-hot, in nominal_columns_inline)
    for col in YES_NO_COLUMNS:
        df = to_binary(df, col, 1, 2)
    return df

def nominal_columns_inline(df : pd.DataFrame) -> pd.DataFrame:
    # Integer codes without order -> one-hot (the pipeline would treat them as numbers)
    for col, (prefix, mapping) in NOMINAL_MAPPINGS.items():
        df = one_hot(df, col, prefix, mapping)
    return df

def course_inline(df : pd.DataFrame) -> pd.DataFrame:
    # Course identifier (code without description) -> one-hot
    return one_hot(df, "Course ID", "Course")

def target_inline(df : pd.DataFrame) -> pd.DataFrame:
    # Low grades (0 = Fail, 1 = DD) -> 1 (risk of dropout)
    df = df.copy()
    df["target"] = (pd.to_numeric(df[TARGET_COL]) <= 1).astype(int)
    return df.drop(columns=[TARGET_COL])

def preproc(df: pd.DataFrame) -> pd.DataFrame:
    """Turns the raw dataset into the standard format (features + 'target' column)."""
    df = df.copy()
    df = binary_columns_inline(df)
    df = nominal_columns_inline(df)
    df = course_inline(df)
    df = target_inline(df)
    return df


if __name__ == "__main__":
    from utils import save_clean_df
    save_clean_df(load(), NAME)
