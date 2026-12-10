"""Clean-rebuild check.

1. Copy the current tables and figures to a temporary folder.
2. Delete the generated tables and figures.
3. Rebuild them with snakemake.
4. Compare the old and the new files.

The check passes when every CSV has the same columns, row order and
values, and every PNG has the same pixels.

Run: python -m src.reproducibility
"""

import filecmp
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

TABLES = Path("results/tables")
FIGURES = Path("results/figures")


def compare_tables(old_dir, new_dir):
    """Compare CSV files. Return a list of problem messages."""
    old_dir = Path(old_dir)
    new_dir = Path(new_dir)

    problems = []

    old_files = sorted(old_dir.glob("*.csv"))

    if not old_files:
        return ["No old tables to compare."]

    for old in old_files:
        new = new_dir / old.name

        if not new.exists():
            problems.append(f"{old.name}: missing after rebuild.")
            continue

        try:
            old_table = pd.read_csv(old)
            new_table = pd.read_csv(new)
        except pd.errors.EmptyDataError:
            problems.append(f"{old.name}: empty or unreadable file.")
            continue

        try:
            pd.testing.assert_frame_equal(
                old_table,
                new_table,
                check_exact=True,
            )
        except AssertionError as error:
            first = str(error).strip().splitlines()[0]
            problems.append(f"{old.name}: {first}")

    new_names = {p.name for p in new_dir.glob("*.csv")}
    old_names = {p.name for p in old_files}

    for extra in sorted(new_names - old_names):
        problems.append(f"{extra}: new file, not in the old results.")

    return problems


def compare_figures(old_dir, new_dir):
    """Compare PNG files byte for byte."""
    old_dir = Path(old_dir)
    new_dir = Path(new_dir)

    problems = []

    old_files = sorted(old_dir.glob("*.png"))

    if not old_files:
        return ["No old figures to compare."]

    for old in old_files:
        new = new_dir / old.name

        if not new.exists():
            problems.append(f"{old.name}: missing after rebuild.")
            continue

        if not filecmp.cmp(old, new, shallow=False):
            problems.append(
                f"{old.name}: pixels or file bytes differ."
            )

    new_names = {p.name for p in new_dir.glob("*.png")}
    old_names = {p.name for p in old_files}

    for extra in sorted(new_names - old_names):
        problems.append(f"{extra}: new file, not in the old results.")

    return problems


def copy_results(backup):
    """Copy tables and figures into the backup folder."""
    backup = Path(backup)

    for folder in (TABLES, FIGURES):
        target = backup / folder.name
        target.mkdir(parents=True, exist_ok=True)

        for file in folder.iterdir():
            if file.suffix in {".csv", ".png"}:
                shutil.copy2(file, target / file.name)


def delete_results():
    """Delete the generated tables and figures."""
    for folder in (TABLES, FIGURES):
        for file in folder.iterdir():
            if file.suffix in {".csv", ".png"}:
                file.unlink()


def rebuild():
    """Run the whole pipeline with snakemake."""
    print("Rebuilding with snakemake --cores 1 ...")

    subprocess.run(
        [sys.executable, "-m", "snakemake", "--cores", "1"],
        check=True,
    )


def main():
    if not TABLES.exists() or not FIGURES.exists():
        raise SystemExit(
            "Run the pipeline once before this check."
        )

    backup = Path(tempfile.mkdtemp(prefix="cspc_results_"))

    copy_results(backup)
    print(f"Old results copied to {backup}")

    delete_results()
    print("Old tables and figures deleted.")

    rebuild()

    problems = (
        compare_tables(backup / TABLES.name, TABLES)
        + compare_figures(backup / FIGURES.name, FIGURES)
    )

    if problems:
        print("\nThe rebuilt results are NOT the same:")
        for problem in problems:
            print(f"  {problem}")
        print(f"\nOld files are kept in {backup}")
        raise SystemExit(1)

    print("\nAll tables and figures are the same after the rebuild.")
    shutil.rmtree(backup)


if __name__ == "__main__":
    main()
