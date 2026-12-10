from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest
import yaml

from src.evaluate import evaluate_model
from src.future_report import fit_models
from src.sensors import sensor_features
from src.split import make_temporal_splits


ROOT = Path(__file__).resolve().parents[1]

SUBSETS = pd.read_csv(
    ROOT / "results/tables/selected_sensors.csv"
)


@pytest.fixture(scope="module")
def inputs():
    config = yaml.safe_load(
        (ROOT / "config.yaml").read_text(encoding="utf-8")
    )

    df = pd.read_csv(
        ROOT / "data/processed/ethanol_ethylene.csv"
    )

    parts = make_temporal_splits(df, config)

    return parts["train"], parts["validation"], config


@pytest.mark.parametrize("row_number", range(len(SUBSETS)))
def test_selected_sensors_work(row_number, inputs):
    train, validation, config = inputs
    row = SUBSETS.iloc[row_number]

    sensors = [
        int(number)
        for number in row["sensor_ids"].split(";")
    ]

    features = row["features"].split(";")

    assert len(sensors) == int(row["budget"])
    assert len(set(sensors)) == len(sensors)
    assert all(1 <= sensor <= 16 for sensor in sensors)

    assert features == sensor_features(sensors)
    assert len(features) == 8 * len(sensors)
    assert len(features) == int(row["n_features"])

    models = fit_models(train, config, features)

    for name, model in models.items():
        scores, matrix = evaluate_model(
            model, validation, features
        )

        assert scores["n_samples"] == len(validation)
        assert matrix.shape == (2, 2)
        assert matrix.sum() == len(validation)
        assert 0 <= scores["balanced_accuracy"] <= 1

        if name in ["decision_tree", "knn"]:
            assert model.feature_names_in_.tolist() == features


@pytest.mark.parametrize("features", [
    [],
    ["gas_id"],
    ["batch_id"],
    ["concentration_ppmv"],
    ["f001", "f001"],
])
def test_invalid_training_features_are_rejected(features, inputs):
    train, validation, config = inputs

    with pytest.raises(ValueError):
        fit_models(train, config, features)


def test_missing_training_column_is_rejected(inputs):
    train, validation, config = inputs

    with pytest.raises(ValueError):
        fit_models(
            train.drop(columns=["f001"]),
            config,
            ["f001"]
        )


def test_import_does_not_run_the_report():
    check = """
import pandas as pd

def block_read(*args, **kwargs):
    raise RuntimeError("Importing the module tried to read a CSV.")

pd.read_csv = block_read
import src.future_report
"""

    result = subprocess.run(
        [sys.executable, "-c", check],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout == ""