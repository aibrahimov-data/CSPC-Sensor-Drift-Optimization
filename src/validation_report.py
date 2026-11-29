from pathlib import Path

import pandas as pd
import yaml

from sklearn.dummy import DummyClassifier

from src.decision_tree import make_decision_tree, select_depth
from src.knn import make_knn, select_k
from src.evaluate import FEATURES, evaluate_model
from src.split import make_temporal_splits


def main():
    root = Path(__file__).resolve().parents[1]

    config = yaml.safe_load(
        (root / "config.yaml").read_text(encoding="utf-8")
    )

    df = pd.read_csv(
        root / "data/processed/ethanol_ethylene.csv"
    )

    parts = make_temporal_splits(df, config)

    train = parts["train"]
    validation = parts["validation"]

    selection_parts = {
        "train": train,
        "validation": validation
    }

    depths = config["models"]["decision_tree"]["max_depth_values"]
    k_values = config["models"]["knn"]["k_values"]
    seed = config["project"]["random_seed"]

    _, best_depth = select_depth(
        selection_parts, FEATURES, depths, seed
    )

    _, best_k = select_k(
        selection_parts, FEATURES, k_values
    )

    models = {
        "decision_tree": make_decision_tree(best_depth, seed),
        "knn": make_knn(best_k),
        "dummy": DummyClassifier(strategy="most_frequent"),
    }

    output_dir = root / "results/tables"
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    for name, model in models.items():
        model.fit(train[FEATURES], train["gas_id"])

        metrics, matrix = evaluate_model(
            model, validation, FEATURES
        )

        rows.append({
            "model": name,
            "split": "validation",
            **metrics
        })

        matrix_table = pd.DataFrame(
            matrix,
            index=["actual_ethanol", "actual_ethylene"],
            columns=["predicted_ethanol", "predicted_ethylene"],
        )

        matrix_table.to_csv(
            output_dir / f"{name}_validation_confusion.csv",
            index_label="actual_class",
        )

    report = pd.DataFrame(rows)

    path = output_dir / "validation_model_comparison.csv"
    report.to_csv(path, index=False)

    print(
        f"Selected tree depth: {best_depth}; "
        f"selected KNN k: {best_k}"
    )
    print(report.to_string(index=False))
    print(f"\nSaved: {path}")
    print(
        "These are source-validation results, "
        "not future-test results."
    )


if __name__ == "__main__":
    main()