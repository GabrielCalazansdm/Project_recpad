"""2. OULAD - Open University Learning Analytics Dataset (Kaggle mirror).
Description: https://analyse.kmi.open.ac.uk/open_dataset

Fixes compared with the original notebook:
- Scores are aggregated by student + module + presentation (before it was only by
  student, which mixed different modules).
- Only assessments up to EARLY_DAYS days after the course start are used, to avoid
  leakage (who drops out submits fewer assessments over the whole course).
- Students who had already unregistered before the cut-off are removed.
"""
import os

import kagglehub
import pandas as pd

NAME = "02_oulad_aggregated"
EARLY_DAYS = 60
KEYS = ["id_student", "code_module", "code_presentation"]


TABLES = ["studentInfo", "studentAssessment", "assessments", "studentRegistration"]

# highest_education is ordinal: each level becomes a number, from lowest to highest
EDUCATION_ORDER = {
    "No Formal quals": 0,
    "Lower Than A Level": 1,
    "A Level or Equivalent": 2,
    "HE Qualification": 3,
    "Post Graduate Qualification": 4,
}

# imd_band is ordinal: 0 = 0-10% (most deprived area) ... 9 = 90-100% (least deprived).
# The raw data writes the 2nd band without the "%" ("10-20"); both spellings are accepted.
IMD_ORDER = {
    "0-10%": 0, "10-20%": 1, "10-20": 1, "20-30%": 2, "30-40%": 3, "40-50%": 4,
    "50-60%": 5, "60-70%": 6, "70-80%": 7, "80-90%": 8, "90-100%": 9,
}

# age_band is ordinal
AGE_ORDER = {"0-35": 0, "35-55": 1, "55<=": 2}


""" Dataset information
    Source: Open University (UK), Open University Learning Analytics Dataset (OULAD).
    Official description: https://analyse.kmi.open.ac.uk/open_dataset
    Mirror used for download: https://www.kaggle.com/datasets/rocki37/open-university-learning-analytics-dataset
    License: CC BY 4.0.
    Raw data: 32593 enrollments (student + module + presentation) in 7 modules and 4
    presentations (2013-2014), split in several tables. preproc uses studentInfo,
    studentAssessment, assessments and studentRegistration and returns one row per
    enrollment (26361 rows after removing who had already left before day EARLY_DAYS).

    Citation: J. Kuzilek, M. Hlosta, Z. Zdrahal (2017). "Open University Learning Analytics
    dataset". Scientific Data 4, 170171. DOI: 10.1038/sdata.2017.171

Dataset columns (after preproc)
    code_module -> module (course) code: AAA, BBB, CCC, DDD, EEE, FFF, GGG

    code_presentation -> presentation (offering) of the module: year + start month
        B - starts in February
        J - starts in October
        e.g. 2013B, 2013J, 2014B, 2014J

    gender -> F - female, M - male

    region -> geographic region where the student lived during the presentation:
        East Anglian Region, East Midlands Region, Ireland, London Region, North Region,
        North Western Region, Scotland, South East Region, South Region, South West Region,
        Wales, West Midlands Region, Yorkshire Region

    highest_education -> highest education level on entry to the module, converted by
        preproc to an ordinal number (EDUCATION_ORDER):
        0 - No Formal quals
        1 - Lower Than A Level
        2 - A Level or Equivalent
        3 - HE Qualification
        4 - Post Graduate Qualification

    imd_band -> Index of Multiple Deprivation band of the place where the student lived,
        converted by preproc to an ordinal number (IMD_ORDER):
        0 - 0-10% (most deprived areas), 1 - 10-20%, 2 - 20-30%, ..., 9 - 90-100%
        (least deprived). Missing in the raw data for some students (kept as missing;
        the model pipeline fills it with the median). Note: the raw data writes the
        second band as "10-20" (no %).

    age_band -> converted by preproc to an ordinal number (AGE_ORDER):
        0 - 0-35, 1 - 35-55, 2 - 55<=

    num_of_prev_attempts -> number of times the student had already attempted the module

    studied_credits -> total credits of the modules the student was studying

    disability -> converted by preproc to binary: 1 - declared a disability (Y),
        0 - did not (N)

    avg_assessment_score -> (created by preproc) mean score (0-100) of the assessments
        submitted up to day EARLY_DAYS of the presentation; empty if none was submitted

    num_assessments -> (created by preproc) number of assessments submitted up to day
        EARLY_DAYS

    target -> (created by preproc) 1 if final_result == "Withdrawn", 0 for
        Distinction / Pass / Fail
"""

def load() -> pd.DataFrame:
    """Downloads the raw tables and applies preproc."""
    path = kagglehub.dataset_download("rocki37/open-university-learning-analytics-dataset")
    raw = {t: pd.read_csv(os.path.join(path, f"{t}.csv")) for t in TABLES}
    return preproc(raw)


def assessments_inline(df : pd.DataFrame, raw : dict) -> pd.DataFrame:
    # Adds the mean score and the number of assessments submitted up to EARLY_DAYS
    # (only the start of the course, to avoid leakage)
    sa = raw["studentAssessment"].merge(
        raw["assessments"][["id_assessment", "code_module", "code_presentation", "date"]],
        on="id_assessment",
    )
    sa["date"] = pd.to_numeric(sa["date"], errors="coerce")
    sa = sa[sa["date"] <= EARLY_DAYS]
    sa["score"] = pd.to_numeric(sa["score"], errors="coerce")

    avg_scores = (
        sa.groupby(KEYS)["score"]
        .agg(avg_assessment_score="mean", num_assessments="count")
        .reset_index()
    )
    df = df.merge(avg_scores, on=KEYS, how="left")
    df["num_assessments"] = df["num_assessments"].fillna(0).astype(int)

    return df

def early_withdrawals_inline(df : pd.DataFrame, raw : dict) -> pd.DataFrame:
    # Removes who had already unregistered before EARLY_DAYS (the dropout would have
    # already happened)
    reg = raw["studentRegistration"][KEYS + ["date_unregistration"]].copy()
    reg["date_unregistration"] = pd.to_numeric(reg["date_unregistration"], errors="coerce")
    df = df.merge(reg, on=KEYS, how="left")
    df = df[~(df["date_unregistration"] <= EARLY_DAYS)]
    df = df.drop(columns=["date_unregistration"])

    return df

def highest_education_inline(df : pd.DataFrame) -> pd.DataFrame:
    # Ordinal education level (0 to 4) instead of text categories
    df = df.copy()
    df["highest_education"] = df["highest_education"].map(EDUCATION_ORDER)

    return df

def imd_band_inline(df : pd.DataFrame) -> pd.DataFrame:
    # Ordinal deprivation band (0 to 9); missing values stay NaN
    df = df.copy()
    df["imd_band"] = df["imd_band"].map(IMD_ORDER)

    return df

def age_band_inline(df : pd.DataFrame) -> pd.DataFrame:
    # Ordinal age band (0 to 2)
    df = df.copy()
    df["age_band"] = df["age_band"].map(AGE_ORDER)

    return df

def disability_inline(df : pd.DataFrame) -> pd.DataFrame:
    # Declared disability: 'Y' -> 1, 'N' -> 0
    df = df.copy()
    df["disability"] = df["disability"].map({"Y": 1, "N": 0})

    return df

def preproc(raw: dict) -> pd.DataFrame:
    """Joins the raw tables ({name: DataFrame}, see TABLES) into one row per
    student + module + presentation, in the standard format (features + 'target')."""
    df = raw["studentInfo"].copy()
    df = assessments_inline(df, raw)
    df = early_withdrawals_inline(df, raw)
    df = highest_education_inline(df)
    df = imd_band_inline(df)
    df = age_band_inline(df)
    df = disability_inline(df)

    # 'Withdrawn' -> 1 (dropout), the others -> 0
    df["target"] = (df["final_result"] == "Withdrawn").astype(int)
    return df.drop(columns=["id_student", "final_result"])


if __name__ == "__main__":
    from utils import save_clean_df
    save_clean_df(load(), NAME)
