from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import balanced_accuracy_score, f1_score

from src.split import make_temporal_splits


FEATURES = [f"f{i:03d}" for i in range(1, 129)]
TARGET = "gas_id"


def make_decision_tree(max_depth=3, random_state=42):
    return DecisionTreeClassifier(
        criterion="entropy",
        max_depth=max_depth,
        random_state=random_state
    )
    

def select_depth(parts, feature_cols, depth_values, random_state=42):
    train = parts["train"]
    validation = parts["validation"]

    rows = []
    best_score = -1.0
    best_depth = None

    # Candidate order: 2, 3, 5, 8, None.
    # Keep the first depth when validation scores are equal.
    for depth in depth_values:
        model = make_decision_tree(depth, random_state)
        model.fit(train[feature_cols], train[TARGET])

        train_predictions = model.predict(train[feature_cols])
        val_predictions = model.predict(validation[feature_cols])

        train_ba = balanced_accuracy_score(
            train[TARGET], train_predictions
        )

        val_ba = balanced_accuracy_score(
            validation[TARGET], val_predictions
        )

        val_f1 = f1_score(
            validation[TARGET], val_predictions,
            average="macro", labels=[1, 2], zero_division=0
        )

        rows.append({
            "max_depth": "None" if depth is None else str(depth),
            "train_ba": train_ba,
            "validation_ba": val_ba,
            "validation_macro_f1": val_f1
        })

        if val_ba > best_score:
            best_score = val_ba
            best_depth = depth

    return pd.DataFrame(rows), best_depth


def main():
    project_root = Path(__file__).resolve().parents[1]

    config = yaml.safe_load(
        (project_root / "config.yaml").read_text(encoding="utf-8")
    )

    df = pd.read_csv(
        project_root / "data/processed/ethanol_ethylene.csv"
    )

    parts = make_temporal_splits(df, config)

    depths = config["models"]["decision_tree"]["max_depth_values"]
    seed = config["project"]["random_seed"]

    table, best_depth = select_depth(
        parts, FEATURES, depths, seed
    )

    tables_dir = project_root / "results/tables"
    figures_dir = project_root / "results/figures"

    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    csv_path = tables_dir / "decision_tree_validation.csv"
    table.to_csv(csv_path, index=False)

    print(table.to_string(index=False))
    print(f"\nSelected depth: {best_depth}")
    print("Selection: highest validation BA; first candidate on ties.")

    source = parts["source_train"]

    final_model = make_decision_tree(best_depth, seed)
    final_model.fit(source[FEATURES], source[TARGET])

    plt.figure(figsize=(18, 9))

    plot_tree(
        final_model,
        feature_names=FEATURES,
        class_names=["Ethanol", "Ethylene"],
        filled=True,
        rounded=True,
        max_depth=3,
        fontsize=8
    )

    plt.title("Source-trained Decision Tree: display limited to depth 3")
    plt.tight_layout()

    image_path = figures_dir / "decision_tree.png"
    plt.savefig(image_path, dpi=160)
    plt.close()

    print(f"Final source training rows: {len(source)}")
    print(f"Saved: {csv_path}")
    print(f"Saved: {image_path}")


if __name__ == "__main__":
    main()