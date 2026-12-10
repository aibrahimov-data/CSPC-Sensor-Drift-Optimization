from copy import deepcopy
from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.evaluate import FEATURES
from src.recalibration import (
    add_zero_baseline_delta,
    load_batch_pools,
    run_recalibration,
    select_calibration_samples,
)


def make_pool(n_per_gas=20):
    rows = []

    for gas in (1, 2):
        for number in range(n_per_gas):
            rows.append({
                "sample_id": f"b7_g{gas}_{number}",
                "batch_id": 7,
                "gas_id": gas,
                "concentration_ppmv": 50.0 + number,
                "f001": float(gas + number),
            })

    return pd.DataFrame(rows)


def test_sample_is_balanced_and_the_right_size():
    pool = make_pool()

    chosen = select_calibration_samples(pool, 5, seed=11)

    assert len(chosen) == 10
    assert chosen["gas_id"].value_counts().to_dict() == {1: 5, 2: 5}
    assert chosen["sample_id"].is_unique


def test_zero_budget_gives_empty_rows():
    pool = make_pool()

    chosen = select_calibration_samples(pool, 0, seed=11)

    assert chosen.empty
    assert list(chosen.columns) == list(pool.columns)


def test_negative_budget_is_rejected():
    pool = make_pool()

    with pytest.raises(ValueError):
        select_calibration_samples(pool, -1, seed=11)


def test_budget_must_be_whole_number():
    pool = make_pool()

    with pytest.raises(ValueError):
        select_calibration_samples(pool, 2.5, seed=11)


def test_small_pool_is_rejected():
    pool = make_pool(n_per_gas=3)

    with pytest.raises(ValueError):
        select_calibration_samples(pool, 5, seed=11)


def test_same_seed_gives_same_rows():
    pool = make_pool()

    first = select_calibration_samples(pool, 5, seed=11)
    second = select_calibration_samples(pool, 5, seed=11)

    assert list(first["sample_id"]) == list(second["sample_id"])


def test_chosen_rows_come_from_the_pool_only():
    pool = make_pool()

    chosen = select_calibration_samples(pool, 5, seed=11)

    assert set(chosen["sample_id"]).issubset(set(pool["sample_id"]))

    labels_in_pool = pool.set_index("sample_id")["gas_id"]
    chosen_labels = [labels_in_pool[s] for s in chosen["sample_id"]]

    assert chosen_labels == list(chosen["gas_id"])


def test_pool_and_locked_are_separate():
    data = make_pool(n_per_gas=10)

    roles = []
    for gas in (1, 2):
        roles += ["calibration_pool"] * 5 + ["locked_test"] * 5

    membership = pd.DataFrame({
        "sample_id": list(data["sample_id"]),
        "batch_id": 7,
        "role": roles,
    })

    pool, locked = load_batch_pools(membership, 7, data)

    assert set(pool["gas_id"]) == {1, 2}
    assert set(locked["gas_id"]) == {1, 2}
    assert set(pool["sample_id"]).isdisjoint(set(locked["sample_id"]))
    assert "f001" in pool.columns


def test_batch_without_locked_test_is_rejected():
    data = make_pool(n_per_gas=10)

    membership = pd.DataFrame({
        "sample_id": list(data["sample_id"]),
        "batch_id": 7,
        "role": ["calibration_pool"] * 20,
    })

    with pytest.raises(ValueError):
        load_batch_pools(membership, 7, data)


def make_run_demo(n_source=30, n_pool=20, n_locked=10):
    """Small dataset: source rows plus a batch-7 pool and locked test."""
    root = Path(__file__).resolve().parents[1]

    config = yaml.safe_load(
        (root / "config.yaml").read_text(encoding="utf-8")
    )

    config = deepcopy(config)
    config["recalibration"]["budgets_per_class"] = [0, 5, 20]
    config["recalibration"]["sampling_seeds"] = [11, 22]

    rows = []

    def add(prefix, batch, gas, number):
        row = {
            name: float(gas * 10 + number % 7)
            for name in FEATURES
        }

        row["sample_id"] = f"{prefix}_{gas}_{number}"
        row["batch_id"] = batch
        row["gas_id"] = gas
        rows.append(row)

    for gas in (1, 2):
        for number in range(n_source):
            add("s", 1, gas, number)

        for number in range(n_pool):
            add("p", 7, gas, number)

        for number in range(n_locked):
            add("l", 7, gas, number)

    data = pd.DataFrame(rows)

    source = data[data["sample_id"].str.startswith("s_")].copy()
    pool = data[data["sample_id"].str.startswith("p_")].copy()
    locked = data[data["sample_id"].str.startswith("l_")].copy()

    return source, pool, locked, config


def test_one_row_per_budget_seed_and_model():
    source, pool, locked, config = make_run_demo()
    features = FEATURES[:8]

    table = run_recalibration(
        source, pool, locked, config, 7,
        feature_cols=features, sensor_ids=[1],
    )

    assert len(table) == 2 * 3 * 3

    keys = [
        "sampling_seed",
        "calibration_per_class",
        "model",
    ]

    assert not table.duplicated(subset=keys).any()
    assert set(table["model"]) == {
        "knn", "decision_tree", "dummy"
    }
    assert table["n_sensors"].eq(1).all()
    assert table["batch_id"].eq(7).all()


def test_training_rows_grow_with_the_budget():
    source, pool, locked, config = make_run_demo()
    features = FEATURES[:8]

    table = run_recalibration(
        source, pool, locked, config, 7,
        feature_cols=features, sensor_ids=[1],
    )

    knn = table[table["model"] == "knn"]

    sizes = {
        budget: int(group["n_train_rows"].iloc[0])
        for budget, group in knn.groupby("calibration_per_class")
    }

    assert sizes[0] == len(source)
    assert sizes[5] == len(source) + 10
    assert sizes[20] == len(source) + 40
    assert knn.loc[
        knn["calibration_per_class"] == 20, "n_calibration_samples"
    ].eq(40).all()


def test_zero_budget_repeats_and_has_no_delta():
    source, pool, locked, config = make_run_demo()
    features = FEATURES[:8]

    table = run_recalibration(
        source, pool, locked, config, 7,
        feature_cols=features, sensor_ids=[1],
    )

    zero = table[table["calibration_per_class"] == 0]

    for name, group in zero.groupby("model"):
        assert group["balanced_accuracy"].nunique() == 1

    table = add_zero_baseline_delta(table)

    zero = table[table["calibration_per_class"] == 0]

    assert zero["delta_balanced_accuracy"].abs().max() == 0


def test_same_settings_give_the_same_table():
    source, pool, locked, config = make_run_demo()
    features = FEATURES[:8]

    first = run_recalibration(
        source, pool, locked, config, 7,
        feature_cols=features, sensor_ids=[1],
    )

    second = run_recalibration(
        source, pool, locked, config, 7,
        feature_cols=features, sensor_ids=[1],
    )

    pd.testing.assert_frame_equal(first, second)


def test_locked_test_cannot_be_training_data():
    source, pool, locked, config = make_run_demo()
    features = FEATURES[:8]

    shared = locked.copy()
    source = pd.concat([source, shared], ignore_index=True)

    with pytest.raises(ValueError):
        run_recalibration(
            source, pool, locked, config, 7,
            feature_cols=features, sensor_ids=[1],
        )
