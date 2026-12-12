"""
Lab: Dummy classifier baseline on gas sensor data
Train a most-frequent dummy classifier and check it on the validation split.
Run: python dummy_baseline.py
"""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import yaml
from sklearn.dummy import DummyClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix
from src.split import make_temporal_splits


# ---------- setup ----------
project_root = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser()
parser.add_argument("--demo", action="store_true", help="Run using artificial demonstration data")
args = parser.parse_args()

with open(project_root / "config.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)


# ---------- 1: load data ----------
if args.demo:
    print("Using ARTIFICIAL demo data")

    # fake data, NOT real sensor measurements
    rng = np.random.default_rng(42)
    rows = []

    for batch in range(1, 11):
        for gas in [1, 2]:
            for _ in range(10):
                row = {"batch_id": batch, "gas_id": gas}
                for i in range(1, 129):
                    row["f" + str(i).zfill(3)] = rng.normal()
                rows.append(row)

    df = pd.DataFrame(rows)

else:
    data_path = project_root / "data" / "processed" / "ethanol_ethylene.csv"

    if not data_path.exists():
        raise FileNotFoundError("Processed dataset not found. Ask Ismayil to complete src/parse.py or use --demo.")

    df = pd.read_csv(data_path)

splits = make_temporal_splits(df, config)
train_df = splits["train"]
validation_df = splits["validation"]


# ---------- 2: dummy classifier ----------
feature_columns = ["f" + str(i).zfill(3) for i in range(1, 129)]
required_columns = feature_columns + ["gas_id"]

# check columns are there
missing = set(required_columns) - set(train_df.columns)
if missing:
    raise ValueError("Missing columns in training: " + str(sorted(missing)))

missing = set(required_columns) - set(validation_df.columns)
if missing:
    raise ValueError("Missing columns in validation: " + str(sorted(missing)))

X_train = train_df[feature_columns]
y_train = train_df["gas_id"]
X_val = validation_df[feature_columns]
y_val = validation_df["gas_id"]

model = DummyClassifier(strategy="most_frequent")
model.fit(X_train, y_train)
predictions = model.predict(X_val)

ba = balanced_accuracy_score(y_val, predictions)
macroF1 = f1_score(y_val, predictions, average="macro", labels=[1, 2], zero_division=0)
cm = confusion_matrix(y_val, predictions, labels=[1, 2])

print("\n===== DUMMY CLASSIFIER =====")
print("Training samples:", len(train_df))
print("Validation samples:", len(validation_df))
print("\nBalanced Accuracy: %.4f" % ba)
print("Macro F1 Score: %.4f" % macroF1)
print("\nConfusion Matrix:")
print(cm)