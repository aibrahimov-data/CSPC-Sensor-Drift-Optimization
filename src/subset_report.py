"""
Lab: Sensor subset performance
Train every sensor subset on the source data and score it on the future batches (no recalibration).
Run: python subset_performance.py
"""

from pathlib import Path
import pandas as pd
import yaml
from src.split import make_temporal_splits
from src.sensors import sensor_features
from src.future_report import prepare_test_sets, fit_models
from src.evaluate import evaluate_model


# ---------- setup ----------
root = Path(__file__).resolve().parents[1]

config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
df = pd.read_csv(root / "data/processed/ethanol_ethylene.csv")

parts = make_temporal_splits(df, config)
source, future = parts["source_train"], parts["future_test"]

if set(source["sample_id"]) & set(future["sample_id"]):
    raise ValueError("Source and future overlap")

testSets, membership = prepare_test_sets(future, config)

tables = root / "results/tables"
saved = pd.read_csv(tables / "future_split_membership.csv")
pd.testing.assert_frame_equal(saved.sort_values("sample_id").reset_index(drop=True),
                              membership.sort_values("sample_id").reset_index(drop=True))

subsets = pd.read_csv(tables / "selected_sensors.csv")


# ---------- 1: score every subset ----------
rows = []

for _, row in subsets.iterrows():
    sensors = [int(s) for s in row["sensor_ids"].split(";")]
    features = row["features"].split(";")
    budget = int(row["budget"])

    if (len(sensors) != budget or len(set(sensors)) != budget or not all(1 <= s <= 16 for s in sensors)
            or features != sensor_features(sensors) or len(features) != 8*budget):
        raise ValueError("Invalid sensor subset")

    models = fit_models(source, config, features)

    for name, model in models.items():
        for batch, test in testSets.items():
            scores, matrix = evaluate_model(model, test, features)

            rows.append({"strategy": row["strategy"],
                         "n_sensors": budget,
                         "sensor_ids": row["sensor_ids"],
                         "seed": row["seed"],
                         "model": name,
                         "batch_id": batch,
                         "test_group": "locked_test" if batch in config["recalibration"]["target_batches"] else "full_batch",
                         "calibration_per_class": 0,
                         **scores,
                         "cm_11": int(matrix[0, 0]),
                         "cm_12": int(matrix[0, 1]),
                         "cm_21": int(matrix[1, 0]),
                         "cm_22": int(matrix[1, 1])})


# ---------- 2: save ----------
report = pd.DataFrame(rows)
report.to_csv(tables / "subset_performance.csv", index=False)

print("Wrote", len(report), "rows to results/tables/subset_performance.csv")