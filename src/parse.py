"""
Lab: UCI gas sensor array parser
Read the 10 UCI batch files, keep ethanol and ethylene, and save the data and an audit table.
Run: python parse.py
"""

from pathlib import Path
import math
import pandas as pd
import numpy as np


# ---------- setup ----------
project_root = Path(__file__).resolve().parents[1]

raw_folder = project_root / "data" / "raw" / "uci270"
output_folder = project_root / "data" / "processed"
output_folder.mkdir(parents=True, exist_ok=True)

featureColumns = ["f" + str(i).zfill(3) for i in range(1, 129)]


# ---------- 1: read all batches ----------
allBatches = []

for batch_id in range(1, 11):
    filename = "batch" + str(batch_id) + ".dat"

    batch_files = list(raw_folder.rglob(filename))
    if len(batch_files) != 1:
        raise FileNotFoundError("Expected exactly one " + filename + ", found " + str(len(batch_files)))

    batch_path = batch_files[0]

    print("Reading " + filename + "...")

    rows = []

    with open(batch_path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            # (1) split the line, 1 header + 128 features
            parts = line.strip().split()

            if len(parts) != 129:
                raise ValueError("Error in " + batch_path.name + ", line " + str(line_number) + ": Expected 129 fields, received " + str(len(parts)))

            header = parts[0].split(";")

            if len(header) != 2:
                raise ValueError("Error in " + batch_path.name + ", line " + str(line_number) + ": Invalid gas/concentration header")

            gas_id = int(header[0])
            concentration = float(header[1])

            if gas_id not in range(1, 7):
                raise ValueError("Error in " + batch_path.name + ", line " + str(line_number) + ": Invalid gas ID: " + str(gas_id))
            if not math.isfinite(concentration) or concentration <= 0:
                raise ValueError("Error in " + batch_path.name + ", line " + str(line_number) + ": Invalid concentration")

            # (2) features
            features = {}

            for item in parts[1:]:
                index_str, separator, value_str = item.partition(":")

                if separator != ":":
                    raise ValueError("Error in " + batch_path.name + ", line " + str(line_number) + ": Invalid feature: " + item)

                index = int(index_str)
                value = float(value_str)

                if not 1 <= index <= 128:
                    raise ValueError("Error in " + batch_path.name + ", line " + str(line_number) + ": Invalid feature index: " + str(index))
                if not math.isfinite(value):
                    raise ValueError("Error in " + batch_path.name + ", line " + str(line_number) + ": Non-finite feature value: " + item)

                feature_name = "f" + str(index).zfill(3)

                if feature_name in features:
                    raise ValueError("Error in " + batch_path.name + ", line " + str(line_number) + ": Duplicate feature: " + feature_name)

                features[feature_name] = value

            if len(features) != 128:
                raise ValueError("Error in " + batch_path.name + ", line " + str(line_number) + ": Missing sensor features")

            row = {"gas_id": gas_id, "concentration_ppmv": concentration}

            for i in range(1, 129):
                feature_name = "f" + str(i).zfill(3)
                row[feature_name] = features[feature_name]

            row["batch_id"] = batch_id
            row["sample_id"] = "b" + str(batch_id).zfill(2) + "_" + str(line_number).zfill(5)

            rows.append(row)

    if not rows:
        raise ValueError("Empty batch file: " + str(batch_path))

    batch_df = pd.DataFrame(rows)
    column_order = ["sample_id", "batch_id", "gas_id", "concentration_ppmv"] + featureColumns
    batch_df = batch_df[column_order]

    print("  Observations:", len(batch_df))

    allBatches.append(batch_df)

full_df = pd.concat(allBatches, ignore_index=True)

if not full_df["sample_id"].is_unique:
    raise ValueError("Duplicate sample IDs found")

print("\n===== DATASET SUMMARY =====\n"
      "Total observations:", len(full_df), "\n"
      "Total columns:", len(full_df.columns), "\n"
      "Total batches:", full_df["batch_id"].nunique(), "\n"
      "\nGas distribution:\n" + str(full_df["gas_id"].value_counts().sort_index()))


# ---------- 2: ethanol and ethylene only ----------
binary_df = full_df[full_df["gas_id"].isin([1, 2])].copy()
binary_df = binary_df.reset_index(drop=True)

expected_counts = {1: 2565,   # ethanol
                   2: 2926}   # ethylene
actual_counts = binary_df["gas_id"].value_counts().to_dict()

if actual_counts != expected_counts:
    raise ValueError("Unexpected gas counts: " + str(actual_counts))
if not binary_df["sample_id"].is_unique:
    raise ValueError("Duplicate sample IDs detected")

print("\n===== BINARY DATASET =====\n"
      "Ethanol:", actual_counts[1], "\n"
      "Ethylene:", actual_counts[2], "\n"
      "Total:", len(binary_df))

# check dataset integrity
assert len(full_df) == 13910
assert len(binary_df) == 5491
assert len(binary_df.columns) == 132
assert binary_df["sample_id"].is_unique
assert not binary_df.isna().any().any()


# ---------- 3: data audit ----------
numeric_columns = ["concentration_ppmv"] + featureColumns
records = []

for batch_id, group in full_df.groupby("batch_id"):
    numeric_data = group[numeric_columns].to_numpy(dtype=float)

    record = {"batch_id": batch_id,
              "total_samples": len(group),
              "ethanol_samples": (group["gas_id"] == 1).sum(),
              "ethylene_samples": (group["gas_id"] == 2).sum(),
              "missing_values": group.isna().sum().sum(),
              "invalid_values": (~np.isfinite(numeric_data)).sum(),
              "duplicate_rows": group.drop(columns=["sample_id"]).duplicated().sum()}

    records.append(record)

audit_df = pd.DataFrame(records)


# ---------- 4: save ----------
full_df.to_csv(output_folder / "all_measurements.csv", index=False)
binary_df.to_csv(output_folder / "ethanol_ethylene.csv", index=False)
audit_df.to_csv(output_folder / "data_audit.csv", index=False)

print("\n===== FILES SAVED =====\n"
      "all_measurements.csv\n"
      "ethanol_ethylene.csv\n"
      "data_audit.csv\n"
      "\nParser completed successfully!")