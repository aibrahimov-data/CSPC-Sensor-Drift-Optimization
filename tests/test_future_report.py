from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from sklearn.tree import DecisionTreeClassifier

from src.evaluate import FEATURES
from src.future_report import prepare_test_sets, fit_models


def make_demo():
    root = Path(__file__).resolve().parents[1]

    config = yaml.safe_load(
        (root / "config.yaml").read_text(encoding="utf-8")
    )

    rows = []

    for batch in range(1, 11):
        for gas in [1, 2]:
            for number in range(10):
                row = {
                    name: float(gas + batch)
                    for name in FEATURES
                }

                row["sample_id"] = f"b{batch}_g{gas}_{number}"
                row["batch_id"] = batch
                row["gas_id"] = gas

                rows.append(row)

    df = pd.DataFrame(rows)

    source = df[df["batch_id"] <= 5].copy()
    future = df[df["batch_id"] >= 6].copy()

    return source, future, config


def test_regular_batches_keep_all_rows():
    source, future, config = make_demo()
    tests, membership = prepare_test_sets(future, config)

    for batch in [6, 8, 9]:
        expected = future[future["batch_id"] == batch]

        assert set(tests[batch]["sample_id"]) == set(
            expected["sample_id"]
        )

    assert membership["sample_id"].is_unique

    assert set(membership["sample_id"]) == set(
        future["sample_id"]
    )


def test_locked_rows_are_separate_from_calibration():
    source, future, config = make_demo()
    tests, membership = prepare_test_sets(future, config)

    for batch in [7, 10]:
        rows = membership[membership["batch_id"] == batch]

        candidates = set(
            rows.loc[
                rows["role"] == "calibration_pool",
                "sample_id"
            ]
        )

        locked = set(tests[batch]["sample_id"])

        assert candidates.isdisjoint(locked)
        assert len(locked) == 6
        assert candidates | locked == set(rows["sample_id"])
        assert set(tests[batch]["gas_id"]) == {1, 2}


def test_locked_rows_repeat():
    source, future, config = make_demo()

    first, membership1 = prepare_test_sets(future, config)
    second, membership2 = prepare_test_sets(future, config)

    pd.testing.assert_frame_equal(
        membership1, membership2
    )


def test_calibration_budget_does_not_change_test_rows():
    source, future, config = make_demo()

    changed = deepcopy(config)
    changed["recalibration"]["budgets_per_class"] = [20]
    changed["recalibration"]["sampling_seeds"] = [999]

    first, membership1 = prepare_test_sets(future, config)
    second, membership2 = prepare_test_sets(future, changed)

    pd.testing.assert_frame_equal(
        membership1, membership2
    )


def test_models_fit_source_data(monkeypatch):
    source, future, config = make_demo()
    original_fit = DecisionTreeClassifier.fit

    def checked_fit(self, X, y, *args, **kwargs):
        pd.testing.assert_frame_equal(
            X, source[FEATURES]
        )

        pd.testing.assert_series_equal(
            y, source["gas_id"]
        )

        return original_fit(
            self, X, y, *args, **kwargs
        )

    monkeypatch.setattr(
        DecisionTreeClassifier,
        "fit",
        checked_fit
    )

    models = fit_models(source, config)

    scaler = models["knn"].named_steps["standardscaler"]

    assert np.allclose(
        scaler.mean_,
        source[FEATURES].mean().to_numpy()
    )

    assert not np.allclose(
        scaler.mean_,
        future[FEATURES].mean().to_numpy()
    )