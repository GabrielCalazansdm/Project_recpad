"""6. xAPI-Edu-Data (Students' Academic Performance - Kaggle).

Description: https://www.kaggle.com/datasets/aljarah/xAPI-Edu-Data
"""
import kagglehub
import pandas as pd

from utils import first_csv
from bases.encoding import to_binary, to_ordinal

NAME = "06_kaggle_xapi_edu"

STAGE_ORDER = ["lowerlevel", "MiddleSchool", "HighSchool"]

# The two columns spell some countries differently ("KW" / "KuwaIT")
COUNTRY_ALIASES = {"kw": "kuwait"}


""" Dataset information
    Source: Kaggle, "Students' Academic Performance Dataset" (xAPI-Edu-Data).
    Description: https://www.kaggle.com/datasets/aljarah/xAPI-Edu-Data
    Instances: 480 students, 16 features + Class. Collected from the Kalboard 360 learning
    management system with the Experience API (xAPI): demographic, academic background
    and behavior in the LMS (participation, resources, announcements, discussions).
    No missing values.

    Citation: E. A. Amrieh, T. Hamtini, I. Aljarah (2016). "Mining Educational Data to
    Predict Student's academic Performance using Ensemble Methods". International Journal
    of Database Theory and Application, 9(8), 119-136.

Dataset columns
    gender -> F - female, M - male
    Nationality -> student's nationality: Egypt, Iran, Iraq, Jordan, KW (Kuwait), Lybia,
        Morocco, Palestine, SaudiArabia, Syria, Tunis, USA, lebanon, venzuela
    PlaceofBirth -> student's place of birth (same countries; Kuwait written "KuwaIT")
    StageID -> educational level: lowerlevel, MiddleSchool, HighSchool
    GradeID -> grade the student belongs to: G-02, G-04 ... G-12
    SectionID -> classroom: A, B, C
    Topic -> course topic: Arabic, Biology, Chemistry, English, French, Geology, History,
        IT, Math, Quran, Science, Spanish
    Semester -> F - first, S - second
    Relation -> parent responsible for the student: Father, Mum

    raisedhands -> number of times the student raised the hand in the classroom (0-100)
    VisITedResources -> number of times the student visited course content (0-100)
    AnnouncementsView -> number of times the student checked new announcements (0-100)
    Discussion -> number of times the student participated in discussion groups (0-100)

    ParentAnsweringSurvey -> parent answered the surveys provided by the school: Yes, No
    ParentschoolSatisfaction -> parent's satisfaction with the school: Good, Bad
    StudentAbsenceDays -> number of absence days: Under-7, Above-7

    Class -> total grade interval:
        L - low level (0-69)
        M - middle level (70-89)
        H - high level (90-100)
        (removed by preproc after creating the target)
    target -> (created by preproc) 1 if Class == "L", 0 for M / H

Transformations applied by preproc
    - binary columns -> 0/1: gender (1 = M), Semester (1 = S, second), Relation (1 = Mum),
      ParentAnsweringSurvey (1 = Yes), ParentschoolSatisfaction (1 = Good),
      StudentAbsenceDays (1 = Above-7)
    - StageID -> ordinal: lowerlevel 0, MiddleSchool 1, HighSchool 2
    - GradeID -> grade number: G-02 -> 2 ... G-12 -> 12
    - Nationality and PlaceofBirth -> is_foreign: 1 if the nationality differs from the
      place of birth (55 students, 11%), 0 otherwise; both columns are removed. The
      dataset does not say in which country the schools are (179 students are from
      Kuwait and 172 from Jordan), so "foreign" means born outside the country of
      nationality
    - SectionID, Topic are nominal: one-hot is done by the model pipeline
    - target = Class == "L"; Class is removed
"""

def load() -> pd.DataFrame:
    """Downloads the raw dataset and applies preproc."""
    path = kagglehub.dataset_download("aljarah/xAPI-Edu-Data")
    return preproc(pd.read_csv(first_csv(path)))


def binary_columns_inline(df : pd.DataFrame) -> pd.DataFrame:
    # Two-valued columns -> 0/1
    df = to_binary(df, "gender", "M", "F")
    df = to_binary(df, "Semester", "S", "F")
    df = to_binary(df, "Relation", "Mum", "Father")
    df = to_binary(df, "ParentAnsweringSurvey", "Yes", "No")
    df = to_binary(df, "ParentschoolSatisfaction", "Good", "Bad")
    df = to_binary(df, "StudentAbsenceDays", "Above-7", "Under-7")
    return df

def stage_inline(df : pd.DataFrame) -> pd.DataFrame:
    # Educational level: lowerlevel 0, MiddleSchool 1, HighSchool 2
    return to_ordinal(df, "StageID", STAGE_ORDER)

def grade_inline(df : pd.DataFrame) -> pd.DataFrame:
    # Grade "G-02" ... "G-12" -> 2 ... 12
    df = df.copy()
    df["GradeID"] = df["GradeID"].str.replace("G-", "", regex=False).astype(int)
    return df

def foreign_inline(df : pd.DataFrame) -> pd.DataFrame:
    # Nationality different from the place of birth -> is_foreign = 1
    df = df.copy()
    def country(s):
        s = s.str.strip().str.lower()
        return s.replace(COUNTRY_ALIASES)
    df["is_foreign"] = (country(df["NationalITy"]) != country(df["PlaceofBirth"])).astype(int)
    return df.drop(columns=["NationalITy", "PlaceofBirth"])

def target_inline(df : pd.DataFrame) -> pd.DataFrame:
    # 'L' (Low-Level) -> 1 (risk), 'M' / 'H' -> 0
    df = df.copy()
    df["target"] = (df["Class"] == "L").astype(int)
    return df.drop(columns=["Class"])

def preproc(df: pd.DataFrame) -> pd.DataFrame:
    """Turns the raw dataset into the standard format (features + 'target' column)."""
    df = df.copy()
    df = binary_columns_inline(df)
    df = stage_inline(df)
    df = grade_inline(df)
    df = foreign_inline(df)
    df = target_inline(df)
    return df


if __name__ == "__main__":
    from utils import save_clean_df
    save_clean_df(load(), NAME)
