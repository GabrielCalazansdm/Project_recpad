"""Cada módulo expõe NAME (nome do CSV de saída) e load() -> DataFrame com coluna 'target'."""
from . import (
    b01_uci_dropout,
    b02_oulad,
    b03_student_math,
    b04_student_portuguese,
    b05_turkey_higher_ed,
    b06_xapi_edu,
    b07_online_adaptability,
    b08_dropout_benchmark,
    b09_telco_churn,
    b10_bank_churn,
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
    b09_telco_churn,
    b10_bank_churn,
]
