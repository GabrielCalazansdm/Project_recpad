"""10. Student Performance on an Entrance Examination (UCI ID: 582).

Description: https://archive.ics.uci.edu/dataset/582/student+performance+on+an+entrance+examination
"""
import pandas as pd
from ucimlrepo import fetch_ucirepo

from bases.encoding import to_binary, to_ordinal

NAME = "10_uci_entrance_exam"
TARGET_COL = "Performance"

# Grade bands of the Class X / XII percentages, from lowest to highest
PERCENTAGE_ORDER = ["Average", "Good", "Vg", "Excellent"]
# "time" comes as number words
TIME_ORDER = ["ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN"]


""" Dataset information
    Source: UCI Machine Learning Repository, ID 582.
    Description: https://archive.ics.uci.edu/dataset/582/student+performance+on+an+entrance+examination
    Instances: 666 candidates who qualified in the medical Common Entrance Examination (CEE)
    for admission to the medical colleges of Assam (India) in one year; data collected by
    Prof. Jiten Hazarika (dataset created in 2018). 11 features + Performance, all
    categorical, no missing values. The license and the citation are not stated in the
    UCI metadata. Like datasets 03, 04 and 06, the target is a risk of low performance,
    not dropout.

Dataset columns
    Gender -> sex of the candidate: male, female
    Caste -> caste of the candidate: General, OBC, SC, ST
    coaching -> whether the candidate attended coaching classes:
        WA - within Assam
        OA - outside Assam
        NO - did not attend
    Class_ten_education -> board where the candidate studied at Class X level:
        SEBA, CBSE, OTHERS
    twelve_education -> board where the candidate studied at Class XII level:
        AHSEC, CBSE, OTHERS
    medium -> medium of instruction at Class XII level: ENGLISH, ASSAMESE, OTHERS
    Class_X_Percentage -> percentage band secured at Class X: Average, Good, Vg (very
        good), Excellent
    Class_XII_Percentage -> percentage band secured at Class XII: Average, Good, Vg,
        Excellent
    Father_occupation -> BANK_OFFICIAL, BUSINESS, COLLEGE_TEACHER, CULTIVATOR, DOCTOR,
        ENGINEER, SCHOOL_TEACHER, OTHERS
    Mother_occupation -> same categories as Father_occupation, plus HOUSE_WIFE
    time -> not described in the source; number words ONE ... SEVEN (most candidates
        have ONE or TWO)

    Performance -> performance band in the CEE: Average, Good, Vg, Excellent
        (removed by preproc after creating the target)
    target -> (created by preproc) 1 if Performance == "Average" (lowest band), 0 otherwise

Transformations applied by preproc
    - Gender -> 1 = male, 0 = female
    - Class_X_Percentage, Class_XII_Percentage -> ordinal: Average 0, Good 1, Vg 2,
      Excellent 3
    - time -> number: ONE 1 ... SEVEN 7
    - Caste, coaching, Class_ten_education, twelve_education, medium, Father_occupation,
      Mother_occupation are nominal: one-hot is done by the model pipeline
    - target = Performance == "Average"; Performance is removed
"""

def load() -> pd.DataFrame:
    """Downloads the raw dataset and applies preproc."""
    uci = fetch_ucirepo(id=582)
    raw = pd.concat([uci.data.features, uci.data.targets], axis=1)
    return preproc(raw)


def gender_inline(df : pd.DataFrame) -> pd.DataFrame:
    # Gender -> 1 = male, 0 = female
    return to_binary(df, "Gender", "male", "female")

def percentage_inline(df : pd.DataFrame) -> pd.DataFrame:
    # Percentage bands -> Average 0, Good 1, Vg 2, Excellent 3
    df = to_ordinal(df, "Class_X_Percentage", PERCENTAGE_ORDER)
    df = to_ordinal(df, "Class_XII_Percentage", PERCENTAGE_ORDER)
    return df

def time_inline(df : pd.DataFrame) -> pd.DataFrame:
    # Number words -> 1 ... 7
    df = to_ordinal(df, "time", TIME_ORDER)
    df["time"] = df["time"] + 1
    return df

def target_inline(df : pd.DataFrame) -> pd.DataFrame:
    # Lowest performance band in the exam -> 1 (risk)
    df = df.copy()
    df["target"] = (df[TARGET_COL] == "Average").astype(int)
    return df.drop(columns=[TARGET_COL])

def preproc(df: pd.DataFrame) -> pd.DataFrame:
    """Turns the raw dataset into the standard format (features + 'target' column)."""
    df = df.copy()
    df = gender_inline(df)
    df = percentage_inline(df)
    df = time_inline(df)
    df = target_inline(df)
    return df


if __name__ == "__main__":
    from utils import save_clean_df
    save_clean_df(load(), NAME)
