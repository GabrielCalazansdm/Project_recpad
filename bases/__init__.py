"""One dataset per module. Each module exposes:

- NAME: name of the output CSV in datasets_evasao/;
- load(): downloads the raw dataset and returns preproc(raw);
- preproc(raw): every transformation of the dataset (binary target in 'target',
  removal of identifiers and of columns that would leak the answer, type
  conversions, encodings). It downloads nothing, so it can be applied to a local copy.

The preprocessing shared by the models (imputation, z-score, one-hot) lives in
models/preprocessing.py and is fitted inside each fold.
"""
from . import (
    b01_uci_dropout,
    b02_oulad,
    b03_student_math,
    b04_student_portuguese,
    b05_turkey_higher_ed,
    b06_xapi_edu,
    b07_online_adaptability,
    b08_dropout_benchmark,
    b09_upv_dropout,
    b10_entrance_exam,
)

ALL_BASES = [
    b01_uci_dropout,
    b02_oulad,
    b03_student_math,
    b04_student_portuguese,
    b05_turkey_higher_ed,
    b06_xapi_edu,
    b07_online_adaptability,
    b08_dropout_benchmark,
    b09_upv_dropout,
    b10_entrance_exam,
]
