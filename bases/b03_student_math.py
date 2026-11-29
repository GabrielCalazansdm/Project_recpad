"""3. Student Performance - Mathematics (UCI ID: 320, via OpenML).
Description: https://archive.ics.uci.edu/dataset/320/student+performance
"""
import pandas as pd
from sklearn.datasets import fetch_openml
from bases.encoding import strip_quotes, to_binary

NAME = "03_uci_student_math"
OPENML_ID = 42352

YES_NO_COLUMNS = ["schoolsup", "famsup", "paid", "activities", "nursery", "higher",
                  "internet", "romantic"]


""" Dataset information
    Source: UCI Machine Learning Repository, ID 320 (CC BY 4.0), via OpenML ID 42352.
    Description: https://archive.ics.uci.edu/dataset/320/student+performance
    OpenML: https://www.openml.org/d/42352
    Instances: 395 students of the Mathematics course in two Portuguese secondary schools,
    30 features + grades G1, G2, G3. Data collected from school reports and questionnaires.

    Citation: P. Cortez, A. Silva (2008). "Using Data Mining to Predict Secondary School
    Student Performance". Proceedings of 5th FUture BUsiness TEChnology Conference
    (FUBUTEC 2008), pp. 5-12, Porto, Portugal.

Dataset columns
    school -> GP - Gabriel Pereira, MS - Mousinho da Silveira
    sex -> F - female, M - male
    age -> student's age (15 to 22)
    address -> home address type: U - urban, R - rural
    famsize -> family size: LE3 - less or equal to 3, GT3 - greater than 3
    Pstatus -> parent's cohabitation status: T - living together, A - apart

    Medu / Fedu -> mother's / father's education:
        0 - none
        1 - primary education (4th grade)
        2 - 5th to 9th grade
        3 - secondary education
        4 - higher education

    Mjob / Fjob -> mother's / father's job:
        teacher, health (health care related), services (civil services, e.g.
        administrative or police), at_home, other

    reason -> reason to choose this school: home (close to home), reputation, course
        (course preference), other
    guardian -> student's guardian: mother, father, other

    traveltime -> home to school travel time:
        1 - <15 min, 2 - 15 to 30 min, 3 - 30 min to 1 hour, 4 - >1 hour
    studytime -> weekly study time:
        1 - <2 hours, 2 - 2 to 5 hours, 3 - 5 to 10 hours, 4 - >10 hours
    failures -> number of past class failures (n if 1 <= n < 3, else 4)

    schoolsup -> extra educational support (yes / no)
    famsup -> family educational support (yes / no)
    paid -> extra paid classes within the course subject (yes / no)
    activities -> extra-curricular activities (yes / no)
    nursery -> attended nursery school (yes / no)
    higher -> wants to take higher education (yes / no)
    internet -> Internet access at home (yes / no)
    romantic -> with a romantic relationship (yes / no)

    famrel -> quality of family relationships (1 - very bad ... 5 - excellent)
    freetime -> free time after school (1 - very low ... 5 - very high)
    goout -> going out with friends (1 - very low ... 5 - very high)
    Dalc -> workday alcohol consumption (1 - very low ... 5 - very high)
    Walc -> weekend alcohol consumption (1 - very low ... 5 - very high)
    health -> current health status (1 - very bad ... 5 - very good)
    absences -> number of school absences (0 to 93)

    G1 -> first period grade (0 to 20)    - removed by preproc (leakage)
    G2 -> second period grade (0 to 20)   - removed by preproc (leakage)
    G3 -> final grade (0 to 20)           - removed by preproc after creating the target
    target -> (created by preproc) 1 if G3 < 10 (fail), 0 otherwise

Transformations applied by preproc
    - quotes around the texts are removed (OpenML returns "'yes'", "'GP'")
    - school is removed (see the column description above)
    - binary columns -> 0/1: sex (1 = M), address (1 = U, urban),
      famsize (1 = GT3), Pstatus (1 = T, living together) and the yes/no columns
      schoolsup, famsup, paid, activities, nursery, higher, internet, romantic (1 = yes)
    - Medu, Fedu, traveltime, studytime, failures, famrel, freetime, goout, Dalc, Walc,
      health are already ordinal numbers and are kept
    - Mjob, Fjob, reason, guardian are nominal: one-hot is done by the model pipeline
    - target = G3 < 10; G1, G2, G3 are removed
"""

def load() -> pd.DataFrame:
    """Downloads the raw dataset and applies preproc."""
    data = fetch_openml(data_id=OPENML_ID, as_frame=True, parser="auto")
    return preproc(data.frame)


def quotes_inline(df : pd.DataFrame) -> pd.DataFrame:
    # OpenML returns the texts with quotes ("'yes'", "'GP'")
    return strip_quotes(df)

def binary_columns_inline(df : pd.DataFrame) -> pd.DataFrame:
    # Two-valued columns -> 0/1
    df = to_binary(df, "sex", "M", "F")
    df = to_binary(df, "address", "U", "R")
    df = to_binary(df, "famsize", "GT3", "LE3")
    df = to_binary(df, "Pstatus", "T", "A")
    for col in YES_NO_COLUMNS:
        df = to_binary(df, col, "yes", "no")
    return df

def school_inline(df : pd.DataFrame) -> pd.DataFrame:
    # The school is removed: in Mathematics it barely separates dropout (32.4% GP x
    # 37.0% MS, only 46 MS students) and, with two schools, it works as an institution ID
    return df.drop(columns=["school"])

def target_inline(df : pd.DataFrame) -> pd.DataFrame:
    # Final grade < 10 = risk / failure; G1 and G2 are removed to avoid leakage
    df = df.copy()
    df["target"] = (pd.to_numeric(df["G3"]) < 10).astype(int)
    return df.drop(columns=["G1", "G2", "G3"])

def preproc(df: pd.DataFrame) -> pd.DataFrame:
    """Turns the raw dataset into the standard format (features + 'target' column)."""
    df = df.copy()
    df = quotes_inline(df)
    df = school_inline(df)
    df = binary_columns_inline(df)
    df = target_inline(df)
    return df


if __name__ == "__main__":
    from utils import save_clean_df
    save_clean_df(load(), NAME)
