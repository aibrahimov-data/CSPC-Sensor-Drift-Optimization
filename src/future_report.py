from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

from sklearn.dummy import DummyClassifier

from src.decision_tree import make_decision_tree
from src.knn import make_knn
from src.evaluate import FEATURES, evaluate_model
from src.split import (
    make_temporal_splits,
    make_recalibration_split,
)


def prepare_test_sets(future, config):
    if not future["sample_id"].is_unique:
        raise ValueError("Future sample IDs must be unique.")

    test_sets = {}
    records = []

    targets = config["recalibration"]["target_batches"]

    for batch in config["splitting"]["test_batches"]:
        if batch in targets:
            candidates, test = make_recalibration_split(
                future, batch, config
            )

            groups = [
                ("calibration_pool", candidates),
                ("locked_test", test),
            ]

        else:
            test = future[
                future["batch_id"] == batch
            ].copy()

            groups = [("full_batch", test)]

        test_sets[batch] = test

        for role, group in groups:
            record = group[
                ["sample_id", "batch_id"]
            ].copy()

            record["role"] = role
            records.append(record)

    membership = pd.concat(records, ignore_index=True)

    if not membership["sample_id"].is_unique:
        raise ValueError(
            "An observation appears in more than one group."
        )

    if set(membership["sample_id"]) != set(future["sample_id"]):
        raise ValueError(
            "Some future observations have no assigned group."
        )

    return test_sets, membership


def fit_models(source, config, feature_cols=None):
    if feature_cols is None:
        feature_cols = FEATURES

    feature_cols = list(feature_cols)

    if not feature_cols or len(feature_cols) != len(set(feature_cols)):
        raise ValueError(
            "Choose a nonempty list of unique features."
        )

    if not set(feature_cols).issubset(FEATURES):
        raise ValueError(
            "Only sensor features can be used for training."
        )

    required = set(feature_cols) | {"gas_id"}

    if not required.issubset(source.columns):
        raise ValueError(
            "Training data is missing required columns."
        )

    depth = config["models"]["decision_tree"]["selected_depth"]
    k = config["models"]["knn"]["selected_k"]
    seed = config["project"]["random_seed"]

    models = {
        "decision_tree": make_decision_tree(depth, seed),
        "knn": make_knn(k),
        "dummy": DummyClassifier(strategy="most_frequent"),
    }

    for model in models.values():
        model.fit(
            source[feature_cols],
            source["gas_id"]
        )

    return models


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
    future = parts["future_test"]

    if set(source["sample_id"]) & set(future["sample_id"]):
        raise ValueError(
            "Source and future observations overlap."
        )

    test_sets, membership = prepare_test_sets(
        future, config
    )

    tables = root / "results/tables"
    figures = root / "results/figures"

    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    # Keep the same test rows on later runs.
    split_path = tables / "future_split_membership.csv"

    if split_path.exists():
        old = pd.read_csv(split_path)
        old = old.sort_values("sample_id").reset_index(drop=True)

        new = membership.sort_values("sample_id")
        new = new.reset_index(drop=True)

        pd.testing.assert_frame_equal(old, new)

    else:
        membership.to_csv(split_path, index=False)

    models = fit_models(source, config)
    targets = config["recalibration"]["target_batches"]

    rows = []

    for name, model in models.items():
        for batch, test in test_sets.items():
            scores, matrix = evaluate_model(
                model, test, FEATURES
            )

            row = {
                "model": name,
                "batch_id": batch,
                "test_group": (
                    "locked_test"
                    if batch in targets
                    else "full_batch"
                ),
                "n_sensors": 16,
                "calibration_per_class": 0,
                **scores,
                "ethanol_as_ethanol": int(matrix[0, 0]),
                "ethanol_as_ethylene": int(matrix[0, 1]),
                "ethylene_as_ethanol": int(matrix[1, 0]),
                "ethylene_as_ethylene": int(matrix[1, 1]),
            }

            rows.append(row)

    report = pd.DataFrame(rows)

    report.to_csv(
        tables / "future_batch_performance.csv",
        index=False
    )

    plt.figure(figsize=(9, 5))

    for name in models:
        results = report[report["model"] == name]

        plt.plot(
            results["batch_id"],
            results["balanced_accuracy"],
            marker="o",
            label=name
        )

    plt.xticks(
        [6, 7, 8, 9, 10],
        [
            "6\nfull",
            "7\nlocked",
            "8\nfull",
            "9\nfull",
            "10\nlocked",
        ]
    )

    plt.ylim(0, 1.05)
    plt.xlabel("Batch (groups are not equal time intervals)")
    plt.ylabel("Balanced Accuracy")
    plt.title("16 sensors, no recalibration")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        figures / "future_batch_accuracy.png",
        dpi=160
    )

    plt.close()

    columns = [
        "model",
        "batch_id",
        "test_group",
        "n_samples",
        "balanced_accuracy",
        "macro_f1",
    ]

    print(report[columns].to_string(index=False))
    print("\nSaved the batch scores, split membership and figure.")


if __name__ == "__main__":
    main()