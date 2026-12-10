from copy import deepcopy
from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.evaluate import FEATURES
from src.frontier import (
    applicable_subsets,
    load_subsets,
    run_frontier,
)
from src.sensors import sensor_features


def write_subsets(tmp_path):
    rows = [
        {
            "strategy": "all",
            "budget": 16,
            "seed": "",
            "sensor_ids": ";".join(str(s) for s in range(1, 17)),
            "criterion": "full array",
        },
        {
            "strategy": "importance",
            "budget": 2,
            "seed": "",
            "sensor_ids": "1;2",
            "criterion": "test row",
        },
        {
            "strategy": "random",
            "budget": 2,
            "seed": "11",
            "sensor_ids": "3;4",
            "criterion": "test row",
        },
        {
            "strategy": "random",
            "budget": 2,
            "seed": "22",
            "sensor_ids": "5;6",
            "criterion": "test row",
        },
    ]

    for row in rows:
        row["features"] = ";".join(
            sensor_features([int(s) for s in row["sensor_ids"].split(";")])
        )
        row["n_features"] = len(sensor_features(
            [int(s) for s in row["sensor_ids"].split(";")]
        ))

    path = tmp_path / "selected_sensors.csv"
    pd.DataFrame(rows).to_csv(path, index=False)

    return path


def test_subsets_are_parsed_and_checked(tmp_path):
    path = write_subsets(tmp_path)

    table = load_subsets(path)

    assert len(table) == 4
    assert table.loc[0, "feature_list"] == FEATURES
    assert table.loc[2, "sensor_list"] == [3, 4]
    assert table.loc[2, "feature_list"] == sensor_features([3, 4])


def test_wrong_features_are_rejected(tmp_path):
    path = write_subsets(tmp_path)

    table = pd.read_csv(path)
    table.loc[1, "features"] = table.loc[1, "features"].replace(
        "f009", "f010"
    )
    table.to_csv(path, index=False)

    with pytest.raises(ValueError):
        load_subsets(path)


def test_random_row_without_seed_is_rejected(tmp_path):
    path = write_subsets(tmp_path)

    table = pd.read_csv(path, dtype={"seed": str})
    table.loc[2, "seed"] = ""
    table.to_csv(path, index=False)

    with pytest.raises(ValueError):
        load_subsets(path)


def test_random_rows_use_only_their_seed(tmp_path):
    subsets = load_subsets(write_subsets(tmp_path))

    first = applicable_subsets(subsets, 11)
    second = applicable_subsets(subsets, 22)

    assert len(first) == 3
    assert set(first["strategy"]) == {"all", "importance", "random"}
    assert list(first.loc[first["strategy"] == "random", "seed"]) == ["11"]
    assert list(second.loc[second["strategy"] == "random", "seed"]) == ["22"]


def make_demo(tmp_path, budgets=(0, 5), seeds=(11, 22)):
    root = Path(__file__).resolve().parents[1]

    config = yaml.safe_load(
        (root / "config.yaml").read_text(encoding="utf-8")
    )

    config = deepcopy(config)
    config["recalibration"]["budgets_per_class"] = list(budgets)
    config["recalibration"]["sampling_seeds"] = list(seeds)

    rows = []

    def add(prefix, batch, gas, number):
        row = {
            name: float(gas * 10 + number % 5)
            for name in FEATURES
        }

        row["sample_id"] = f"{prefix}_{gas}_{number}"
        row["batch_id"] = batch
        row["gas_id"] = gas
        rows.append(row)

    for gas in (1, 2):
        for number in range(20):
            add("s", 1, gas, number)

        for number in range(20):
            add("p", 7, gas, number)

        for number in range(10):
            add("l", 7, gas, number)

    data = pd.DataFrame(rows)

    source = data[data["sample_id"].str.startswith("s_")].copy()
    pool = data[data["sample_id"].str.startswith("p_")].copy()
    locked = data[data["sample_id"].str.startswith("l_")].copy()

    subsets = load_subsets(write_subsets(tmp_path))

    return source, pool, locked, config, subsets


def test_every_subset_runs_at_every_budget(tmp_path):
    source, pool, locked, config, subsets = make_demo(tmp_path)

    table = run_frontier(source, pool, locked, config, 7, subsets)

    # seed 11 and 22 both get 3 subsets (7 has 4 rows, 1 is seed 11 only).
    expected = (
        len(config["recalibration"]["budgets_per_class"])
        * len(config["recalibration"]["sampling_seeds"])
        * 3
        * 3
    )

    assert len(table) == expected

    assert set(table["model"]) == {
        "knn", "decision_tree", "dummy"
    }

    assert table["calibration_per_class"].isin([0, 5]).all()


def test_subsets_share_the_same_calibration_rows(tmp_path):
    source, pool, locked, config, subsets = make_demo(tmp_path)

    table = run_frontier(source, pool, locked, config, 7, subsets)

    for _, group in table.groupby(
        ["sampling_seed", "calibration_per_class"]
    ):
        assert group["n_train_rows"].nunique() == 1
        assert group["n_calibration_samples"].nunique() == 1


def test_full_array_matches_source_only_fit(tmp_path):
    source, pool, locked, config, subsets = make_demo(tmp_path)

    table = run_frontier(source, pool, locked, config, 7, subsets)

    full = table[
        (table["calibration_per_class"] == 0)
        & (table["n_sensors"] == 16)
        & (table["model"] == "knn")
    ]

    assert len(full) == 2

    from src.future_report import fit_models
    from src.evaluate import evaluate_model

    models = fit_models(source, config, FEATURES)
    scores, _ = evaluate_model(models["knn"], locked, FEATURES)

    assert full["balanced_accuracy"].pipe(
        lambda s: (s - scores["balanced_accuracy"]).abs().max()
    ) == 0
