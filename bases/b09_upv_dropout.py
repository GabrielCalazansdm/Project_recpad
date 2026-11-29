"""9. StudentDropoutDataset - Universitat Politècnica de València (Zenodo, 2018 file).

Description: https://zenodo.org/records/17239943
"""
import hashlib
import os
import urllib.request

import pandas as pd

from bases.encoding import to_binary

NAME = "09_zenodo_upv_dropout"
ACADEMIC_YEAR = 2018
URL = "https://zenodo.org/records/17239943/files/dataset_2018_hash.zip?download=1"
MD5 = "43fc067c88f09797dacbcd83ee83cc28"
CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "project_recpad", "upv")

# Columns that would leak the answer or only identify rows
LEAKAGE_COLUMNS = ["baja_fecha", "matricula_activa"]
ID_COLUMNS = ["dni_hash", "tit_hash", "asi_hash", "grupos_por_tipocredito_hash",
              "caca", "fecha_datos"]
# Flags that come as 1 / empty
FLAG_COLUMNS = ["es_retitulado", "es_adaptado", "impagado_curso_mat"]
# Monthly LMS activity per course, summed per student
LMS_PREFIXES = {"pft_events_": "lms_events", "pft_total_minutes_": "lms_minutes",
                "resource_events_": "resource_events", "n_resource_days_": "resource_days"}


""" Dataset information
    Source: Zenodo, "StudentDropoutDataset", DOI 10.5281/zenodo.17239943 (CC BY 4.0),
    Universitat Politècnica de València (UPV, Spain), a technological university
    focused on STEAM programmes.
    Description: https://zenodo.org/records/17239943
    Data Descriptor: https://www.mdpi.com/2306-5729/10/10/162
    The record has one file per academic year (2018, 2021, 2022); this module uses
    dataset_2018_hash.zip (11.9 MB, CSV with ";" separator and decimal comma).
    Raw data: 152446 rows, one per course enrolment of a student in the 2018 academic
    year, 178 columns (64 of them empty or constant in this file), 20233 students
    of 124 degree programmes. Identifiers and some categories are anonymized (hash).
    Dropout (from the Data Descriptor): a student with pending credits to finish the
    degree who does not enrol at the university for two consecutive academic years.
    In this file 7.1% of the students dropped out.

Dataset columns (raw, used by preproc)
    Student level (same value on every row of the student):
    anyo_ingreso -> year of admission to the degree
    anyo_inicio_estudios -> year the student started university studies
    tipo_ingreso -> admission pathway (15 anonymized codes, e.g. NAP, NAI, ANT)
    nota10_hash, nota14_hash -> admission grades on the 0-10 and 0-14 scales (numbers
        despite the "_hash" suffix)
    preferencia_seleccion -> preference order of the degree in the application
        (1 = first choice)
    campus_hash -> campus / school (40 anonymized values)
    estudios_p_hash, estudios_m_hash -> father's / mother's studies (anonymized letters
        F, L, M, P, R, T; their meaning is not published)
    dedicacion -> TC - full time, TP - part time
    desplazado_hash -> displaced student, i.e. living away from the family home
        (anonymized letters A / B; which letter means "yes" is not published)
    curso_mas_bajo, curso_mas_alto -> lowest / highest year of the degree with enrolled
        courses
    cred_mat1 ... cred_mat6 -> credits enrolled in courses of year 1 ... 6 of the degree
    cred_mat_normal, cred_mat_movilidad, cred_mat_practicas, cred_mat_sem_a,
    cred_mat_sem_b, cred_mat_anu, cred_mat_total -> credits enrolled (regular, mobility,
        internships, 1st / 2nd semester, annual, total)
    cred_sup_normal, cred_sup_espec, cred_sup, cred_sup_sem_a, cred_sup_sem_b,
    cred_sup_anu, cred_sup_total -> credits passed (same breakdown)
    cred_sup_1o ... cred_sup_6o -> credits passed so far in year 1 ... 6 of the degree
    cred_ptes_acta -> credits waiting for the grade record
    practicas, actividades, ajuste, asig1, pract1, activ1, total1 -> other credit counts
        (internships, activities, adjustments); not detailed in the record
    cred_sup_tit -> credits passed in the degree; cred_pend_sup_tit -> credits still
        pending to finish it (note: dropout requires pending credits, so this column is
        structurally related to the target)
    rend_total_ultimo, rend_total_penultimo, rend_total_antepenultimo -> performance
        rate (% of enrolled credits passed) in the last three academic years
    es_retitulado, es_adaptado -> student re-admitted / adapted from an older plan (1)
    impagado_curso_mat -> unpaid enrolment fee (1)
    abandono_hash -> dropout label, anonymized: A = dropout, B = no dropout (A is the
        7.1% minority, with ~121 pending credits and 57% performance against ~19 and
        83% for B)

    Course level (one value per course enrolment, aggregated by preproc):
    nota_asig_hash -> grade in the course (0-10)
    pft_events_<year>_<month>, pft_total_minutes_<year>_<month> -> events and minutes
        in the LMS (PoliformaT) per month
    resource_events_<year>_<month>, n_resource_days_<year>_<month> -> accesses to
        learning resources and days with accesses per month
    (the other monthly LMS / Wi-Fi columns are empty in the 2018 file)

    Removed: dni_hash, tit_hash, asi_hash, grupos_por_tipocredito_hash (identifiers),
    caca, fecha_datos (constant), baja_fecha and matricula_activa (they show the
    withdrawal itself: leakage)

Transformations applied by preproc
    - one row per student (course rows aggregated)
    - course grades -> n_courses, n_courses_graded, grade_mean, grade_min, fail_rate
      (share of graded courses below 5)
    - monthly LMS columns -> lms_events, lms_minutes, resource_events, resource_days
      (sums over courses and months; empty = 0)
    - years_since_start = 2018 - anyo_inicio_estudios; years_in_degree = 2018 -
      anyo_ingreso (the two years are removed)
    - dedicacion -> 1 = TP (part time); desplazado_hash -> 1 = A (meaning not published)
    - es_retitulado, es_adaptado, impagado_curso_mat -> 1 / 0
    - tipo_ingreso, campus_hash, estudios_p_hash, estudios_m_hash are nominal: one-hot
      is done by the model pipeline
    - target = abandono_hash == "A"; abandono_hash is removed
"""

def _download() -> str:
    """Downloads the 2018 zip once (checking its MD5) and returns its path."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, "dataset_2018_hash.zip")
    if not os.path.exists(path):
        urllib.request.urlretrieve(URL, path)
    with open(path, "rb") as f:
        digest = hashlib.md5(f.read()).hexdigest()
    if digest != MD5:
        os.remove(path)
        raise ValueError(f"MD5 of {path} does not match the Zenodo record ({digest})")
    return path


def load() -> pd.DataFrame:
    """Downloads the raw dataset and applies preproc."""
    raw = pd.read_csv(_download(), sep=";", decimal=",", low_memory=False)
    return preproc(raw)


def drop_columns_inline(df : pd.DataFrame) -> pd.DataFrame:
    # Removes empty / constant columns, the leakage columns and the identifiers
    # (dni_hash is kept until the aggregation)
    empty = [c for c in df.columns
             if c != "dni_hash" and df[c].nunique(dropna=False) <= 1]   # empty or constant
    df = df.drop(columns=empty + LEAKAGE_COLUMNS + ID_COLUMNS[1:], errors="ignore")
    return df

def course_grades_inline(df : pd.DataFrame) -> pd.DataFrame:
    # Course grades -> per-student summary
    grades = df.groupby("dni_hash")["nota_asig_hash"]
    summary = pd.DataFrame({
        "n_courses": df.groupby("dni_hash").size(),
        "n_courses_graded": grades.count(),
        "grade_mean": grades.mean(),
        "grade_min": grades.min(),
        "fail_rate": grades.apply(lambda g: (g.dropna() < 5).mean() if g.notna().any() else float("nan")),
    })
    return summary

def lms_inline(df : pd.DataFrame) -> pd.DataFrame:
    # Monthly LMS activity -> sums per student (empty = 0)
    out = {}
    for prefix, name in LMS_PREFIXES.items():
        cols = [c for c in df.columns if c.startswith(prefix)]
        out[name] = df[cols].fillna(0).sum(axis=1).groupby(df["dni_hash"]).sum()
    return pd.DataFrame(out)

def student_columns_inline(df : pd.DataFrame) -> pd.DataFrame:
    # Student-level columns (the same on every course row): first row per student
    course_cols = ["nota_asig_hash"] + [c for c in df.columns
                                        if any(c.startswith(p) for p in LMS_PREFIXES)]
    return df.drop(columns=course_cols).groupby("dni_hash").first()

def aggregate_inline(df : pd.DataFrame) -> pd.DataFrame:
    # One row per student: student columns + course grades + LMS activity
    out = student_columns_inline(df).join(course_grades_inline(df)).join(lms_inline(df))
    return out.reset_index(drop=True)

def years_inline(df : pd.DataFrame) -> pd.DataFrame:
    # Years -> time since the start of the studies / of the degree
    df = df.copy()
    df["years_since_start"] = ACADEMIC_YEAR - df["anyo_inicio_estudios"]
    df["years_in_degree"] = ACADEMIC_YEAR - df["anyo_ingreso"]
    return df.drop(columns=["anyo_inicio_estudios", "anyo_ingreso"])

def binary_columns_inline(df : pd.DataFrame) -> pd.DataFrame:
    # Two-valued columns -> 0/1; 1 / empty flags -> 1 / 0
    df = to_binary(df, "dedicacion", "TP", "TC")
    df = to_binary(df, "desplazado_hash", "A", "B")
    for col in FLAG_COLUMNS:
        df[col] = df[col].fillna(0).astype(int)
    return df

def target_inline(df : pd.DataFrame) -> pd.DataFrame:
    # abandono_hash 'A' = dropout -> 1
    df = df.copy()
    df["target"] = (df["abandono_hash"] == "A").astype(int)
    return df.drop(columns=["abandono_hash"])

def preproc(df: pd.DataFrame) -> pd.DataFrame:
    """Turns the raw dataset (one row per course enrolment) into the standard format
    (one row per student: features + 'target' column)."""
    df = df.copy()
    df = drop_columns_inline(df)
    df = aggregate_inline(df)
    df = years_inline(df)
    df = binary_columns_inline(df)
    df = target_inline(df)
    return df


if __name__ == "__main__":
    from utils import save_clean_df
    save_clean_df(load(), NAME)
