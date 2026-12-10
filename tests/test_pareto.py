import pandas as pd
import pytest

from src.pareto import build_summary, mark_pareto, pareto_table


def make_frontier(rows):
    """rows: (n_sensors, budget, seed, model, ba)"""
    records = []

    for n_sensors, budget, seed, model, ba in rows:
        records.append({
            "batch_id": 7,
            "model": model,
            "strategy": "all",
            "n_sensors": n_sensors,
            "sensor_ids": ";".join(
                str(s) for s in range(1, n_sensors + 1)
            ),
            "seed": "",
            "calibration_per_class": budget,
            "sampling_seed": seed,
            "n_calibration_samples": 2 * budget,
            "balanced_accuracy": ba,
        })

    return pd.DataFrame(records)


def make_points(rows):
    """rows: (n_sensors, n_labels, score)"""
    return pd.DataFrame(
        [
            {
                "batch_id": 7,
                "model": "knn",
                "strategy": "all",
                "n_sensors": n_sensors,
                "sensor_ids": ";",
                "seed": "",
                "calibration_per_class": labels // 2,
                "n_labels": labels,
                "mean_balanced_accuracy": score,
                "std_balanced_accuracy": 0.0,
                "n_seeds": 5,
            }
            for n_sensors, labels, score in rows
        ]
    )


def test_a_cheaper_but_worse_point_is_not_dominated():
    points = make_points([
        (4, 0, 0.85),
        (16, 0, 0.90),
    ])

    result = mark_pareto(points)

    assert result["on_pareto"].all()


def test_more_cost_and_no_gain_is_dominated():
    points = make_points([
        (4, 0, 0.90),
        (16, 0, 0.90),
    ])

    result = mark_pareto(points)

    assert list(result["on_pareto"]) == [True, False]
    assert list(result["n_dominators"]) == [0, 1]


def test_equal_points_do_not_dominate_each_other():
    points = make_points([
        (8, 20, 0.88),
        (8, 20, 0.88),
    ])

    result = mark_pareto(points)

    assert result["on_pareto"].all()


def test_better_score_with_same_cost_removes_the_weaker_point():
    points = make_points([
        (8, 20, 0.80),
        (8, 20, 0.88),
    ])

    result = mark_pareto(points)

    assert list(result["on_pareto"]) == [False, True]


def test_summary_averages_the_seeds():
    table = make_frontier([
        (16, 0, 11, "knn", 0.80),
        (16, 0, 22, "knn", 0.90),
    ])

    summary = build_summary(table)

    assert len(summary) == 1
    assert summary.loc[0, "mean_balanced_accuracy"] == pytest.approx(0.85)
    assert summary.loc[0, "n_seeds"] == 2
    assert summary.loc[0, "n_labels"] == 0


def test_rows_without_a_seed_are_kept():
    table = make_frontier([
        (16, 0, 11, "knn", 0.80),
    ])

    table["seed"] = None

    summary = build_summary(table)

    assert len(summary) == 1
    assert summary.loc[0, "seed"] == ""


def test_summary_rejects_bad_scores():
    table = make_frontier([(16, 0, 11, "knn", 1.5)])

    with pytest.raises(ValueError):
        build_summary(table)


def test_batches_are_compared_separately():
    table = make_frontier([
        (4, 0, 11, "knn", 0.70),
        (16, 0, 11, "knn", 0.90),
    ])

    second = table.copy()
    second["batch_id"] = 10
    second["balanced_accuracy"] = [0.60, 0.50]

    combined = pd.concat([table, second], ignore_index=True)

    result = pareto_table(combined)

    batch_7 = result[result["batch_id"] == 7]
    batch_10 = result[result["batch_id"] == 10]

    assert list(batch_7["on_pareto"]) == [True, True]
    assert list(batch_10["on_pareto"]) == [True, False]


def test_table_is_sorted_by_cost():
    table = make_frontier([
        (16, 0, 11, "knn", 0.80),
        (4, 20, 11, "knn", 0.90),
        (8, 0, 11, "knn", 0.85),
    ])

    result = pareto_table(table)

    assert list(result["n_sensors"]) == [4, 8, 16]
