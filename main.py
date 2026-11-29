"""Baixa e padroniza as 10 bases, salvando cada uma em datasets_evasao/.

Uso:
    python main.py            # todas as bases
    python main.py 1 3 10     # só as bases indicadas
"""
import os
import sys

from bases import ALL_BASES
from utils import OUTPUT_DIR, save_clean_df


def main(selected=None):
    for i, base in enumerate(ALL_BASES, start=1):
        if selected and i not in selected:
            continue
        try:
            save_clean_df(base.load(), base.NAME)
        except Exception as e:
            print(f"[ERRO] Base {i:02d} ({base.NAME}): {e}")
    print("\nConcluído! Verifique a pasta:", os.path.abspath(OUTPUT_DIR))


if __name__ == "__main__":
    main({int(a) for a in sys.argv[1:]} or None)
