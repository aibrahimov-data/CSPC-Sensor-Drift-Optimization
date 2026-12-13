"""Sensor-calibration frontier.

Every sensor subset is trained at every calibration budget and scored on
the locked test. The tables show the trade-off between sensor count,
number of new labels and performance.

Frozen rules used here:
- The same calibration rows are reused for every subset at a given seed.
- A random subset row is used only with its own seed (the protocol pairs
  the subset seed with the calibration sampling seed).
- Deterministic subsets (all, importance, stability, hybrid) run at every
  sampling seed.
- The locked test is used for scoring only.
"""

from pathlib import Path

import pandas as pd
import yaml

from src.evaluate import evaluate_model
from src.future_report import fit_models
from src.recalibration import (
    load_batch_pools,
    select_calibration_samples,
)
from src.sensors import sensor_features
from src.split import make_temporal_splits

STRATEGIES = {"all", "random", "importance", "stability", "hybrid"}


def load_subsets(path):
    """Read selected_sensors.csv and check every row.

    Random rows need a seed. Other rows must have an empty seed.
    Each feature list must be the 8 features of its sensors, in order.
    """
    table = pd.read_csv(
        path,
        dtype={
            "sensor_ids": str,
            "features": str,
            "seed": str,
        },
    )

    needed = {
        "strategy",
        "budget",
        "seed",
        "sensor_ids",
        "features",
    }

    if not needed.issubset(table.columns):
        raise ValueError(
            "selected_sensors.csv needs strategy, budget, seed, "
            "sensor_ids and features columns."
        )

    table["seed"] = table["seed"].fillna("")
    table["sensor_list"] = None
    table["feature_list"] = None

    for index, row in table.iterrows():
        if row["strategy"] not in STRATEGIES:
            raise ValueError(
                f"Unknown strategy on row {index}."
            )

        budget = row["budget"]

        if not float(budget).is_integer():
            raise ValueError(f"Budget on row {index} is not whole.")

        budget = int(budget)

        if not 1 <= budget <= 16:
            raise ValueError(f"Bad budget on row {index}.")

        sensors = [
            int(s) for s in str(row["sensor_ids"]).split(";")
        ]

        features = [
            f.strip() for f in str(row["features"]).split(";")
        ]

        if len(sensors) != budget or len(set(sensors)) != budget:
            raise ValueError(
                f"Row {index} needs {budget} different sensors."
            )

        if not all(1 <= s <= 16 for s in sensors):
            raise ValueError(f"Sensor ID out of range on row {index}.")

        if features != sensor_features(sensors):
            raise ValueError(
                f"Features do not match the sensors on row {index}."
            )

        seed = row["seed"]

        if row["strategy"] == "random":
            if seed == "":
                raise ValueError(
                    f"Random row {index} needs a seed."
                )

            try:
                int(seed)
            except ValueError:
                raise ValueError(
                    f"Seed on row {index} must be a whole number."
                )

        elif seed != "":
            raise ValueError(
                f"Row {index} is not random, so its seed must be empty."
            )

        table.at[index, "sensor_list"] = sensors
        table.at[index, "feature_list"] = features

    keys = ["strategy", "budget", "seed", "sensor_ids"]

    if table.duplicated(subset=keys).any():
        raise ValueError("selected_sensors.csv has duplicate rows.")

    return table


def applicable_subsets(subsets, sampling_seed):
    """Rows to run for one sampling seed.

    Random rows only run with their own seed.
    """
    is_random = subsets["strategy"] == "random"
    own_seed = subsets["seed"] == str(sampling_seed)

    return subsets[~is_random | own_seed]


def run_frontier(source, pool, locked, config, batch, subsets):
    """Train every subset at every budget and score the locked test.

    Output: one row per (sampling seed, budget, subset, model).
    """
    for name, part in (
        ("source", source),
        ("pool", pool),
        ("locked", locked),
    ):
        if not part["sample_id"].is_unique:
            raise ValueError(f"{name} sample IDs must be unique.")

    if set(source["sample_id"]) & set(locked["sample_id"]):
        raise ValueError("Source and locked test overlap.")

    if set(pool["sample_id"]) & set(locked["sample_id"]):
        raise ValueError("Pool and locked test overlap.")

    settings = config["recalibration"]
    budgets = settings["budgets_per_class"]
    seeds = settings["sampling_seeds"]

    rows = []

    for seed in seeds:
        chosen_subsets = applicable_subsets(subsets, seed)

        if chosen_subsets.empty:
            raise ValueError(
                f"No subsets apply to sampling seed {seed}."
            )

        for budget in budgets:
            samples = select_calibration_samples(pool, budget, seed)

            combined = pd.concat(
                [source, samples],
                ignore_index=True,
            )

            if not combined["sample_id"].is_unique:
                raise ValueError(
                    "A sample appears twice in the training data."
                )

            if set(combined["sample_id"]) & set(locked["sample_id"]):
                raise ValueError("Locked rows entered the training data.")

            for _, subset in chosen_subsets.iterrows():
                features = subset["feature_list"]

                models = fit_models(combined, config, features)

                for name, model in models.items():
                    scores, matrix = evaluate_model(
                        model, locked, features
                    )

                    rows.append({
                        "strategy": subset["strategy"],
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
                        "cm_22": int(matrix[1, 1]),
                    })

    return pd.DataFrame(rows)


def main():
    root = Path(__file__).resolve().parents[1]

    config = yaml.safe_load(
        (root / "config.yaml").read_text(encoding="utf-8")
    )

    df = pd.read_csv(
        root / "data/processed/ethanol_ethylene.csv"
    )

    parts = make_temporal_splits(df, config)
    source = parts["source_train"]

    tables = root / "results/tables"
    tables.mkdir(parents=True, exist_ok=True)

    membership = pd.read_csv(
        tables / "future_split_membership.csv"
    )

    subsets = load_subsets(tables / "selected_sensors.csv")

    print(
        f"{len(subsets)} subsets, "
        f"{len(config['recalibration']['budgets_per_class'])} budgets, "
        f"{len(config['recalibration']['sampling_seeds'])} seeds"
    )

    frames = []

    for batch in config["recalibration"]["target_batches"]:
        pool, locked = load_batch_pools(membership, batch, df)

        print(
            f"Batch {batch}: pool {len(pool)} rows, "
            f"locked {len(locked)} rows"
        )

        frames.append(
            run_frontier(
                source, pool, locked, config, batch, subsets
            )
        )

    report = pd.concat(frames, ignore_index=True)

    report.to_csv(
        tables / "frontier_performance.csv",
        index=False,
    )

    knn = report[report["model"] == "knn"]

    summary = knn.pivot_table(
        index=["batch_id", "strategy", "n_sensors"],
        columns="calibration_per_class",
        values="balanced_accuracy",
        aggfunc="mean",
    )

    print()
    print(summary.round(4).to_string())
    print(
        f"\n{len(report)} rows saved to "
        "results/tables/frontier_performance.csv"
    )


if __name__ == "__main__":
    main()
