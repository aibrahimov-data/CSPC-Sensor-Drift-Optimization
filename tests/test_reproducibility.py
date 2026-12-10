import pandas as pd
import pytest
from matplotlib.figure import Figure

from src.reproducibility import compare_figures, compare_tables


def make_png(path, value=0.5):
    figure = Figure()
    figure.add_subplot(111).plot([0, 1], [0, value])
    figure.savefig(path)
    return path


def test_same_tables_pass(tmp_path):
    old = tmp_path / "old"
    new = tmp_path / "new"
    old.mkdir()
    new.mkdir()

    table = pd.DataFrame({
        "model": ["knn", "dummy"],
        "balanced_accuracy": [0.94, 0.5],
    })

    table.to_csv(old / "scores.csv", index=False)
    table.to_csv(new / "scores.csv", index=False)

    assert compare_tables(old, new) == []


def test_changed_value_is_reported(tmp_path):
    old = tmp_path / "old"
    new = tmp_path / "new"
    old.mkdir()
    new.mkdir()

    pd.DataFrame({"a": [1.0, 2.0]}).to_csv(old / "t.csv", index=False)
    pd.DataFrame({"a": [1.0, 2.5]}).to_csv(new / "t.csv", index=False)

    problems = compare_tables(old, new)

    assert len(problems) == 1
    assert problems[0].startswith("t.csv")


def test_changed_row_order_is_reported(tmp_path):
    old = tmp_path / "old"
    new = tmp_path / "new"
    old.mkdir()
    new.mkdir()

    pd.DataFrame({"a": [1, 2]}).to_csv(old / "t.csv", index=False)
    pd.DataFrame({"a": [2, 1]}).to_csv(new / "t.csv", index=False)

    assert len(compare_tables(old, new)) == 1


def test_missing_and_extra_files_are_reported(tmp_path):
    old = tmp_path / "old"
    new = tmp_path / "new"
    old.mkdir()
    new.mkdir()

    pd.DataFrame({"a": [1]}).to_csv(old / "gone.csv", index=False)
    pd.DataFrame({"a": [1]}).to_csv(new / "extra.csv", index=False)

    problems = compare_tables(old, new)

    assert any("gone.csv" in p for p in problems)
    assert any("extra.csv" in p for p in problems)


def test_same_figures_pass(tmp_path):
    old = tmp_path / "old"
    new = tmp_path / "new"
    old.mkdir()
    new.mkdir()

    make_png(old / "plot.png")
    make_png(new / "plot.png")

    assert compare_figures(old, new) == []


def test_different_figures_are_reported(tmp_path):
    old = tmp_path / "old"
    new = tmp_path / "new"
    old.mkdir()
    new.mkdir()

    make_png(old / "plot.png", value=0.5)
    make_png(new / "plot.png", value=0.9)

    problems = compare_figures(old, new)

    assert len(problems) == 1
    assert problems[0].startswith("plot.png")


def test_empty_old_folder_is_reported(tmp_path):
    old = tmp_path / "old"
    new = tmp_path / "new"
    old.mkdir()
    new.mkdir()

    assert compare_tables(old, new) != []
