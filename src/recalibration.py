"""
Lab: Recalibration
Add a few labeled rows from a target batch to the source data, retrain and score on the locked test.
Run: python recalibration.py
"""

from pathlib import Path
import pandas as pd
import yaml
from src.evaluate import FEATURES, evaluate_model
from src.future_report import fit_models
from src.split import make_temporal_splits


# ---------- setup ----------
root = Path(__file__).resolve().parents[1]

config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
df = pd.read_csv(root / "data/processed/ethanol_ethylene.csv")

parts = make_temporal_splits(df, config)
source = parts["source_train"]

tables = root / "results/tables"
tables.mkdir(parents=True, exist_ok=True)

membership = pd.read_csv(tables / "future_split_membership.csv")

targets = config["recalibration"]["target_batches"]
budgets = config["recalibration"]["budgets_per_class"]
seeds = config["recalibration"]["sampling_seeds"]

featureCols = list(FEATURES)
sensorIds = list(range(1, 17))


# ---------- 1: run recalibration for each target batch ----------
frames = []

for batch in targets:

    # (1) split membership into pool and locked test
    needed = {"sample_id", "batch_id", "role"}
    if not needed.issubset(membership.columns):
        raise ValueError("Membership needs sample_id, batch_id and role columns.")
    if not {"sample_id", "gas_id"}.issubset(df.columns):
        raise ValueError("Data needs sample_id and gas_id columns.")
    if not df["sample_id"].is_unique:
        raise ValueError("Dataset sample IDs must be unique.")

    batchRows = membership[membership["batch_id"] == batch]

    if batchRows.empty:
        raise ValueError("No membership rows for batch " + str(batch) + ".")

    poolIds = batchRows.loc[batchRows["role"] == "calibration_pool", "sample_id"]
    lockedIds = batchRows.loc[batchRows["role"] == "locked_test", "sample_id"]

    if poolIds.empty or lockedIds.empty:
        raise ValueError("Batch " + str(batch) + " must have both a pool and a locked test.")
    if set(poolIds) & set(lockedIds):
        raise ValueError("Pool and locked test overlap.")

    pool = df[df["sample_id"].isin(poolIds)].copy()
    locked = df[df["sample_id"].isin(lockedIds)].copy()

    if len(pool) != len(poolIds) or len(locked) != len(lockedIds):
        raise ValueError("Some membership IDs are missing from the data.")

    for name, part in (("pool", pool), ("locked", locked)):
        if set(part["gas_id"]) != set((1, 2)):
            raise ValueError("Batch " + str(batch) + " " + name + " must contain both gases.")

    pool = pool.reset_index(drop=True)
    locked = locked.reset_index(drop=True)

    print("Batch", batch, ": pool", len(pool), "rows, locked", len(locked), "rows")

    # (2) checks on the three parts
    for name, part in (("source", source), ("pool", pool), ("locked", locked)):
        if not part["sample_id"].is_unique:
            raise ValueError(name + " sample IDs must be unique.")

    sourceSet = set(source["sample_id"])
    poolSet = set(pool["sample_id"])
    lockedSet = set(locked["sample_id"])

    if sourceSet & lockedSet:
        raise ValueError("Source and locked test overlap.")
    if poolSet & lockedSet:
        raise ValueError("Pool and locked test overlap.")

    rows = []

    for seed in seeds:
        for budget in budgets:

            # (3) pick balanced calibration samples from the pool
            if pool.empty:
                raise ValueError("The calibration pool is empty.")
            if isinstance(budget, bool) or not isinstance(budget, int):
                raise ValueError("Calibration budget must be a whole number.")
            if budget < 0:
                raise ValueError("Calibration budget cannot be negative.")

            if budget == 0:
                samples = pool.iloc[0:0].copy()
            else:
                picked = []

                for gas in (1, 2):
                    group = pool[pool["gas_id"] == gas]

                    if len(group) < budget:
                        raise ValueError("Not enough calibration samples for gas " + str(gas) + ": need " + str(budget) + ", have " + str(len(group)) + ".")

                    picked.append(group.sample(n=budget, replace=False, random_state=seed))

                samples = pd.concat(picked).reset_index(drop=True)

                if not samples["sample_id"].is_unique:
                    raise ValueError("A calibration sample was chosen twice.")

            # (4) retrain on source + chosen rows
            combined = pd.concat([source, samples], ignore_index=True)

            if not combined["sample_id"].is_unique:
                raise ValueError("A sample appears twice in the training data.")
            if set(combined["sample_id"]) & lockedSet:
                raise ValueError("Locked rows entered the training data.")

            models = fit_models(combined, config, featureCols)

            for name, model in models.items():
                scores, matrix = evaluate_model(model, locked, featureCols)

                rows.append({"strategy": "all",
                             "n_sensors": len(sensorIds),
                             "sensor_ids": ";".join(str(s) for s in sensorIds),
                             "seed": "",
                             "batch_id": batch,
                             "test_group": "locked_test",
                             "sampling_seed": seed,
                             "calibration_per_class": budget,
                             "n_calibration_samples": len(samples),
                             "n_train_rows": len(combined),
                             "model": name,
                             **scores,
                             "cm_11": int(matrix[0, 0]),
                             "cm_12": int(matrix[0, 1]),
                             "cm_21": int(matrix[1, 0]),
                             "cm_22": int(matrix[1, 1])})

    frames.append(pd.DataFrame(rows))


# ---------- 2: delta against budget 0 ----------
table = pd.concat(frames, ignore_index=True)

keys = ["batch_id", "model", "n_sensors", "sensor_ids"]

zero = table[table["calibration_per_class"] == 0]
baseline = zero.groupby(keys)["balanced_accuracy"].mean()
baseline = baseline.rename("zero_balanced_accuracy")

report = table.merge(baseline.reset_index(), on=keys, how="left", validate="many_to_one")

# difference in percentage points
report["delta_balanced_accuracy"] = report["balanced_accuracy"] - report["zero_balanced_accuracy"]

report.to_csv(tables / "recalibration_performance.csv", index=False)


# ---------- 3: print ----------
columns = ["batch_id", "model", "calibration_per_class", "balanced_accuracy", "macro_f1", "delta_balanced_accuracy"]

print("\n" + report[columns].to_string(index=False) + "\n"
      "Saved results/tables/recalibration_performance.csv")