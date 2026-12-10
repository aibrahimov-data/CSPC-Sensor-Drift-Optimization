"""Recalibration sampling.

Recalibration means: take a few target-batch rows whose labels we know,
add them to the source training data, and fit the classifiers again.
It is not physical sensor calibration.

Frozen rules used here:
- Only the calibration pool gives rows. The locked test is never used.
- The sample is balanced: the same number of rows for each gas.
- The same rows are reused for every model and sensor subset.
"""

from pathlib import Path

import pandas as pd
import yaml

from src.evaluate import FEATURES, evaluate_model
from src.future_report import fit_models
from src.split import make_temporal_splits

GASES = (1, 2)
REQUIRED = {"sample_id", "gas_id"}


def select_calibration_samples(candidates, n_per_class, seed=42):
    """Pick a balanced set of labeled rows from the calibration pool.

    Input:
        candidates  - DataFrame with at least sample_id and gas_id.
        n_per_class - how many new labeled rows to take from each gas.
        seed        - sampling seed from the frozen protocol.

    Output:
        DataFrame with only the chosen rows. Index is reset.
        n_per_class=0 gives an empty DataFrame with the same columns.
    """
    if not isinstance(candidates, pd.DataFrame):
        raise ValueError("Candidates must be a pandas DataFrame.")

    if not REQUIRED.issubset(candidates.columns):
        raise ValueError("Candidates need sample_id and gas_id columns.")

    if candidates.empty:
        raise ValueError("The calibration pool is empty.")

    if not candidates["sample_id"].is_unique:
        raise ValueError("Calibration sample IDs must be unique.")

    if not candidates["gas_id"].isin(GASES).all():
        raise ValueError("Calibration labels must be 1 or 2.")

    if isinstance(n_per_class, bool) or not isinstance(n_per_class, int):
        raise ValueError("Calibration budget must be a whole number.")

    if n_per_class < 0:
        raise ValueError("Calibration budget cannot be negative.")

    if n_per_class == 0:
        return candidates.iloc[0:0].copy()

    rows = []

    for gas in GASES:
        group = candidates[candidates["gas_id"] == gas]

        if len(group) < n_per_class:
            raise ValueError(
                "Not enough calibration samples for gas "
                f"{gas}: need {n_per_class}, have {len(group)}."
            )

        rows.append(
            group.sample(
                n=n_per_class,
                replace=False,
                random_state=seed,
            )
        )

    chosen = pd.concat(rows).reset_index(drop=True)

    if not chosen["sample_id"].is_unique:
        raise ValueError("A calibration sample was chosen twice.")

    return chosen


def load_batch_pools(membership, batch, data):
    """Split the saved membership table into pool and locked test.

    The saved membership file only stores sample_id, batch_id and role.
    Labels and sensor values come from the processed dataset.

    Input:
        membership - future_split_membership.csv as a DataFrame.
        batch      - target batch number (7 or 10).
        data       - processed dataset with sample_id and gas_id.

    Output:
        (pool, locked) DataFrames with labels and features.
    """
    needed = {"sample_id", "batch_id", "role"}

    if not needed.issubset(membership.columns):
        raise ValueError(
            "Membership needs sample_id, batch_id and role columns."
        )

    if not {"sample_id", "gas_id"}.issubset(data.columns):
        raise ValueError("Data needs sample_id and gas_id columns.")

    if not data["sample_id"].is_unique:
        raise ValueError("Dataset sample IDs must be unique.")

    rows = membership[membership["batch_id"] == batch]

    if rows.empty:
        raise ValueError(f"No membership rows for batch {batch}.")

    pool_ids = rows.loc[rows["role"] == "calibration_pool", "sample_id"]
    locked_ids = rows.loc[rows["role"] == "locked_test", "sample_id"]

    if pool_ids.empty or locked_ids.empty:
        raise ValueError(
            f"Batch {batch} must have both a pool and a locked test."
        )

    if set(pool_ids) & set(locked_ids):
        raise ValueError("Pool and locked test overlap.")

    pool = data[data["sample_id"].isin(pool_ids)].copy()
    locked = data[data["sample_id"].isin(locked_ids)].copy()

    if len(pool) != len(pool_ids) or len(locked) != len(locked_ids):
        raise ValueError("Some membership IDs are missing from the data.")

    for name, part in (("pool", pool), ("locked", locked)):
        if set(part["gas_id"]) != set(GASES):
            raise ValueError(
                f"Batch {batch} {name} must contain both gases."
            )

    return pool.reset_index(drop=True), locked.reset_index(drop=True)


def run_recalibration(
    source,
    pool,
    locked,
    config,
    batch,
    feature_cols=None,
    sensor_ids=None,
):
    """Train on source + chosen rows, score on the locked test.

    Input:
        source      - batches 1-5 (the original training data).
        pool        - calibration pool of the target batch.
        locked      - locked test of the same batch. Only used for scoring.
        config      - config.yaml as a dictionary.
        batch       - target batch number (7 or 10).
        feature_cols- features to use. None means all 128.
        sensor_ids  - sensor IDs for the report columns.

    Output:
        One row per (sampling seed, budget, model).
    """
    if feature_cols is None:
        feature_cols = list(FEATURES)

    feature_cols = list(feature_cols)

    if sensor_ids is None:
        sensor_ids = list(range(1, 17))

    for name, part in (
        ("source", source),
        ("pool", pool),
        ("locked", locked),
    ):
        if not part["sample_id"].is_unique:
            raise ValueError(f"{name} sample IDs must be unique.")

    source_ids = set(source["sample_id"])
    pool_ids = set(pool["sample_id"])
    locked_ids = set(locked["sample_id"])

    if source_ids & locked_ids:
        raise ValueError("Source and locked test overlap.")

    if pool_ids & locked_ids:
        raise ValueError("Pool and locked test overlap.")

    settings = config["recalibration"]
    budgets = settings["budgets_per_class"]
    seeds = settings["sampling_seeds"]

    rows = []

    for seed in seeds:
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

            if set(combined["sample_id"]) & locked_ids:
                raise ValueError("Locked rows entered the training data.")

            models = fit_models(combined, config, feature_cols)

            for name, model in models.items():
                scores, matrix = evaluate_model(
                    model, locked, feature_cols
                )

                rows.append({
                    "strategy": "all",
                    "n_sensors": len(sensor_ids),
                    "sensor_ids": ";".join(
                        str(s) for s in sensor_ids
                    ),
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
                    "cm_22": int(matrix[1, 1]),
                })

    return pd.DataFrame(rows)


def add_zero_baseline_delta(table):
    """Add delta_balanced_accuracy against the budget-0 mean.

    The comparison uses the same batch, model and sensor set.
    Units are percentage points.
    """
    keys = ["batch_id", "model", "n_sensors", "sensor_ids"]

    zero = table[table["calibration_per_class"] == 0]

    baseline = zero.groupby(keys)["balanced_accuracy"].mean()
    baseline = baseline.rename("zero_balanced_accuracy")

    merged = table.merge(
        baseline.reset_index(),
        on=keys,
        how="left",
        validate="many_to_one",
    )

    merged["delta_balanced_accuracy"] = (
        merged["balanced_accuracy"]
        - merged["zero_balanced_accuracy"]
    )

    return merged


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

    targets = config["recalibration"]["target_batches"]

    frames = []

    for batch in targets:
        pool, locked = load_batch_pools(membership, batch, df)

        print(
            f"Batch {batch}: pool {len(pool)} rows, "
            f"locked {len(locked)} rows"
        )

        frames.append(
            run_recalibration(
                source, pool, locked, config, batch
            )
        )

    report = add_zero_baseline_delta(
        pd.concat(frames, ignore_index=True)
    )

    report.to_csv(
        tables / "recalibration_performance.csv",
        index=False,
    )

    columns = [
        "batch_id",
        "model",
        "calibration_per_class",
        "balanced_accuracy",
        "macro_f1",
        "delta_balanced_accuracy",
    ]

    print()
    print(report[columns].to_string(index=False))
    print("\nSaved results/tables/recalibration_performance.csv")


if __name__ == "__main__":
    main()
