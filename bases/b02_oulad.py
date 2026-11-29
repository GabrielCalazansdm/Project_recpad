"""2. OULAD - Open University Learning Analytics Dataset (espelho no Kaggle).

Correções em relação ao notebook original:
- As notas são agregadas por aluno + disciplina + período (antes era só por aluno,
  o que misturava disciplinas diferentes).
- Só entram avaliações até EARLY_DAYS dias após o início do curso, para evitar
  vazamento (quem evadiu entrega menos avaliações no curso inteiro).
- Alunos que já tinham se desmatriculado antes do corte são removidos.
"""
import os

import kagglehub
import pandas as pd

NAME = "02_oulad_aggregated"
EARLY_DAYS = 60
KEYS = ["id_student", "code_module", "code_presentation"]


def load() -> pd.DataFrame:
    path = kagglehub.dataset_download("rocki37/open-university-learning-analytics-dataset")
    student_info = pd.read_csv(os.path.join(path, "studentInfo.csv"))
    student_assess = pd.read_csv(os.path.join(path, "studentAssessment.csv"))
    assessments = pd.read_csv(os.path.join(path, "assessments.csv"))
    registration = pd.read_csv(os.path.join(path, "studentRegistration.csv"))

    # Notas apenas das avaliações do início do curso
    sa = student_assess.merge(
        assessments[["id_assessment", "code_module", "code_presentation", "date"]],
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
    df = student_info.merge(avg_scores, on=KEYS, how="left")
    df["num_assessments"] = df["num_assessments"].fillna(0).astype(int)

    # Remove quem já tinha saído antes do corte (a evasão já teria acontecido)
    reg = registration[KEYS + ["date_unregistration"]].copy()
    reg["date_unregistration"] = pd.to_numeric(reg["date_unregistration"], errors="coerce")
    df = df.merge(reg, on=KEYS, how="left")
    df = df[~(df["date_unregistration"] <= EARLY_DAYS)]

    # 'Withdrawn' -> 1 (Evasão), demais -> 0
    df["target"] = (df["final_result"] == "Withdrawn").astype(int)
    return df.drop(columns=["id_student", "final_result", "date_unregistration"])


if __name__ == "__main__":
    from utils import save_clean_df
    save_clean_df(load(), NAME)
