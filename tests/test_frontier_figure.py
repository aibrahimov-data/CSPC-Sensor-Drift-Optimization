import pandas as pd
import pytest

from src.frontier_figure import plot_frontier


def make_table():
    rows = []

    for batch in (7, 10):
        for model in ("knn", "decision_tree", "dummy"):
            for sensors in (4, 8, 16):
                for labels in (0, 10, 20, 40):
                    rows.append({
                        "batch_id": batch,
                        "model": model,
                        "strategy": "all",
                        "n_sensors": sensors,
                        "n_labels": labels,
                        "mean_balanced_accuracy": 0.5 + labels / 400,
                    })

    return pd.DataFrame(rows)


def test_figure_file_is_written(tmp_path):
    path = tmp_path / "figures" / "frontier.png"

    result = plot_frontier(make_table(), path)

    assert result == path
    assert path.exists()
    assert path.stat().st_size > 1000


def test_missing_columns_are_rejected(tmp_path):
    table = make_table().drop(columns=["n_labels"])

    with pytest.raises(ValueError):
        plot_frontier(table, tmp_path / "frontier.png")


def test_empty_table_is_rejected(tmp_path):
    table = make_table().iloc[0:0]

    with pytest.raises(ValueError):
        plot_frontier(table, tmp_path / "frontier.png")
