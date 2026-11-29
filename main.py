"""Downloads and standardizes the 10 datasets, saving each one in datasets_evasao/.

Usage:
    python main.py            # all datasets
    python main.py 1 3 10     # only the given datasets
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
            print(f"[ERROR] Dataset {i:02d} ({base.NAME}): {e}")
    print("\nDone! Check the folder:", os.path.abspath(OUTPUT_DIR))


if __name__ == "__main__":
    main({int(a) for a in sys.argv[1:]} or None)
