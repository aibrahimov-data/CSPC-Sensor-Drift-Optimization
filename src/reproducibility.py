"""
Lab: Clean-rebuild check
Copy the results, delete them, rebuild with snakemake and compare old and new files.
Run: python -m src.reproducibility
"""

import filecmp
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import pandas as pd


# ---------- setup ----------
tables = Path("results/tables")
figures = Path("results/figures")

if not tables.exists() or not figures.exists():
    raise SystemExit("Run the pipeline once before this check.")

backup = Path(tempfile.mkdtemp(prefix="cspc_results_"))


# ---------- 1: copy old results ----------
for folder in (tables, figures):
    target = backup / folder.name
    target.mkdir(parents=True, exist_ok=True)

    for file in folder.iterdir():
        if file.suffix in {".csv", ".png"}:
            shutil.copy2(file, target / file.name)

print("Old results copied to", backup)


# ---------- 2: delete results ----------
for folder in (tables, figures):
    for file in folder.iterdir():
        if file.suffix in {".csv", ".png"}:
            file.unlink()

print("Old tables and figures deleted.")


# ---------- 3: rebuild ----------
print("Rebuilding with snakemake --cores 1 ...")
subprocess.run([sys.executable, "-m", "snakemake", "--cores", "1"], check=True)


# ---------- 4: compare ----------
problems = []

#   (1) tables:
oldDir = backup / tables.name
newDir = tables

oldFiles = sorted(oldDir.glob("*.csv"))

if not oldFiles:
    problems.append("No old tables to compare.")
else:
    for old in oldFiles:
        new = newDir / old.name

        if not new.exists():
            problems.append(old.name + ": missing after rebuild.")
            continue

        try:
            oldTable = pd.read_csv(old)
            newTable = pd.read_csv(new)
        except pd.errors.EmptyDataError:
            problems.append(old.name + ": empty or unreadable file.")
            continue

        try:
            pd.testing.assert_frame_equal(oldTable, newTable, check_exact=True)
        except AssertionError as error:
            first = str(error).strip().splitlines()[0]
            problems.append(old.name + ": " + first)

    newNames = {p.name for p in newDir.glob("*.csv")}
    oldNames = {p.name for p in oldFiles}

    for extra in sorted(newNames - oldNames):
        problems.append(extra + ": new file, not in the old results.")

#   (2) figures:
oldDir = backup / figures.name
newDir = figures

oldFiles = sorted(oldDir.glob("*.png"))

if not oldFiles:
    problems.append("No old figures to compare.")
else:
    for old in oldFiles:
        new = newDir / old.name

        if not new.exists():
            problems.append(old.name + ": missing after rebuild.")
            continue

        if not filecmp.cmp(old, new, shallow=False):
            problems.append(old.name + ": pixels or file bytes differ.")

    newNames = {p.name for p in newDir.glob("*.png")}
    oldNames = {p.name for p in oldFiles}

    for extra in sorted(newNames - oldNames):
        problems.append(extra + ": new file, not in the old results.")


# ---------- 5: result ----------
if problems:
    print("\nThe rebuilt results are NOT the same:")
    for problem in problems:
        print("  " + problem)
    print("\nOld files are kept in", backup)
    raise SystemExit(1)

print("\nAll tables and figures are the same after the rebuild.")
shutil.rmtree(backup)