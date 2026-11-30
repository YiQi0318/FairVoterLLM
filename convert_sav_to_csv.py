"""
convert_sav_to_csv.py
---------------------
Converts ANES .sav (SPSS) files to CSV.

Usage
-----
    python convert_sav_to_csv.py

Edit the INPUT_FILES list below to point to your .sav files.
Output CSVs are saved in the same folder as the input files.

Requirements
------------
    pip install pyreadstat pandas
"""

import pyreadstat
import pandas as pd
from pathlib import Path


# ── Edit these paths to match your files ─────────────────────────────────────

INPUT_FILES = [
   
    "/.../anes_timeseries_2012.sav",  
]

# ─────────────────────────────────────────────────────────────────────────────


def convert(sav_path: str) -> None:
    sav_path = Path(sav_path)
    csv_path = sav_path.with_suffix(".csv")

    print(f"\nConverting: {sav_path.name}")
    print(f"  Reading...")

    df, meta = pyreadstat.read_sav(
        str(sav_path),
        apply_value_formats=False,   # keep numeric codes, not text labels
                                     # this matches the 2020 CSV format
    )

    print(f"  Shape   : {df.shape[0]:,} rows × {df.shape[1]:,} columns")
    print(f"  Saving  : {csv_path}")

    df.to_csv(str(csv_path), index=False)

    size_mb = csv_path.stat().st_size / 1_048_576
    print(f"  Done     ({size_mb:.1f} MB)")


if __name__ == "__main__":
    for f in INPUT_FILES:
        convert(f)

    print("\nAll done. Upload the CSV file(s) to verify variable mappings.")