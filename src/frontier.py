"""
Lab: Sensor-calibration frontier
Train every sensor subset at every calibration budget and score on the locked test.
Run: python frontier.py
"""

from pathlib import Path
import pandas as pd
import yaml
from src.evaluate import evaluate_model
from src.future_report import fit_models
from src.recalibration import load_batch_pools, select_calibration_samples
from src.sensors import sensor_features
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


# ---------- 1: load subsets ----------
subsets = pd.read_csv(tables / "selected_sensors.csv", dtype={"sensor_ids": str, "features": str, "seed": str})

needed = {"strategy", "budget", "seed", "sensor_ids", "features"}
if not needed.issubset(subsets.columns):
    raise ValueError("selected_sensors.csv needs strategy, budget, seed, sensor_ids and features columns.")

subsets["seed"] = subsets["seed"].fillna("")
subsets["sensor_list"] = None
subsets["feature_list"] = None

for index, row in subsets.iterrows():
    if row["strategy"] not in {"all", "random", "importance", "stability", "hybrid"}:
        raise ValueError("Unknown strategy on row " + str(index) + ".")

    budget = row["budget"]
    if not float(budget).is_integer():
        raise ValueError("Budget on row " + str(index) + " is not whole.")
    budget = int(budget)
    if not 1 <= budget <= 16:
        raise ValueError("Bad budget on row " + str(index) + ".")

    sensors = [int(s) for s in str(row["sensor_ids"]).split(";")]
    features = [f.strip() for f in str(row["features"]).split(";")]

    if len(sensors) != budget or len(set(sensors)) != budget:
        raise ValueError("Row " + str(index) + " needs " + str(budget) + " different sensors.")
    if not all(1 <= s <= 16 for s in sensors):
        raise ValueError("Sensor ID out of range on row " + str(index) + ".")
    if features != sensor_features(sensors):
        raise ValueError("Features do not match the sensors on row " + str(index) + ".")

    seed = row["seed"]

    # random rows need a seed, the others must have none
    if row["strategy"] == "random":
        if seed == "":
            raise ValueError("Random row " + str(index) + " needs a seed.")
        try:
            int(seed)
        except ValueError:
            raise ValueError("Seed on row " + str(index) + " must be a whole number.")
    elif seed != "":
        raise ValueError("Row " + str(index) + " is not random, so its seed must be empty.")

    subsets.at[index, "sensor_list"] = sensors
    subsets.at[index, "feature_list"] = features

keys = ["strategy", "budget", "seed", "sensor_ids"]
if subsets.duplicated(subset=keys).any():
    raise ValueError("selected_sensors.csv has duplicate rows.")

print(len(subsets), "subsets,", len(config["recalibration"]["budgets_per_class"]), "budgets,", len(config["recalibration"]["sampling_seeds"]), "seeds")


# ---------- 2: run frontier for each batch ----------
frames = []

for batch in config["recalibration"]["target_batches"]:
    pool, locked = load_batch_pools(membership, batch, df)

    print("Batch", batch, ": pool", len(pool), "rows, locked", len(locked), "rows")

    # sample IDs must be unique and not overlap with locked test
    for name, part in (("source", source), ("pool", pool), ("locked", locked)):
        if not part["sample_id"].is_unique:
            raise ValueError(name + " sample IDs must be unique.")
    if set(source["sample_id"]) & set(locked["sample_id"]):
        raise ValueError("Source and locked test overlap.")
    if set(pool["sample_id"]) & set(locked["sample_id"]):
        raise ValueError("Pool and locked test overlap.")

    budgets = config["recalibration"]["budgets_per_class"]
    seeds = config["recalibration"]["sampling_seeds"]

    rows = []

    for seed in seeds:
        # random rows only run with their own seed
        isRandom = subsets["strategy"] == "random"
        ownSeed = subsets["seed"] == str(seed)
        chosenSubsets = subsets[~isRandom | ownSeed]

        if chosenSubsets.empty:
            raise ValueError("No subsets apply to sampling seed " + str(seed) + ".")

        for budget in budgets:
            samples = select_calibration_samples(pool, budget, seed)
            combined = pd.concat([source, samples], ignore_index=True)

            if not combined["sample_id"].is_unique:
                raise ValueError("A sample appears twice in the training data.")
            if set(combined["sample_id"]) & set(locked["sample_id"]):
                raise ValueError("Locked rows entered the training data.")

            for _, subset in chosenSubsets.iterrows():
                features = subset["feature_list"]

                models = fit_models(combined, config, features)

                for name, model in models.items():
                    scores, matrix = evaluate_model(model, locked, features)

                    rows.append({"strategy": subset["strategy"],
                                 "n_sensors": int(subset["budget"]),
                                 "sensor_ids": subset["sensor_ids"],
                                 "seed": subset["seed"],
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


# ---------- 3: save and summary ----------
report = pd.concat(frames, ignore_index=True)
report.to_csv(tables / "frontier_performance.csv", index=False)

knn = report[report["model"] == "knn"]

summary = knn.pivot_table(index=["batch_id", "strategy", "n_sensors"],
                          columns="calibration_per_class",
                          values="balanced_accuracy",
                          aggfunc="mean")

print()
print(summary.round(4).to_string())
print("\n" + str(len(report)) + " rows saved to results/tables/frontier_performance.csv")