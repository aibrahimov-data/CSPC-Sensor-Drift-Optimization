"""
Lab: Validation model comparison
Pick the best tree depth and KNN k, then compare tree, KNN and dummy on the validation split.
Run: python compare_models.py
"""

from pathlib import Path
import pandas as pd
import yaml
from sklearn.dummy import DummyClassifier
from src.decision_tree import make_decision_tree, select_depth
from src.knn import make_knn, select_k
from src.evaluate import FEATURES, evaluate_model
from src.split import make_temporal_splits


# ---------- setup ----------
root = Path(__file__).resolve().parents[1]

config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
df = pd.read_csv(root / "data/processed/ethanol_ethylene.csv")

parts = make_temporal_splits(df, config)

train = parts["train"]
validation = parts["validation"]
selectionParts = {"train": train, "validation": validation}

depths = config["models"]["decision_tree"]["max_depth_values"]
kValues = config["models"]["knn"]["k_values"]
seed = config["project"]["random_seed"]

output_dir = root / "results/tables"
output_dir.mkdir(parents=True, exist_ok=True)


# ---------- 1: select depth and k ----------
_, bestDepth = select_depth(selectionParts, FEATURES, depths, seed)
_, bestK = select_k(selectionParts, FEATURES, kValues)

models = {"decision_tree": make_decision_tree(bestDepth, seed),
          "knn": make_knn(bestK),
          "dummy": DummyClassifier(strategy="most_frequent")}


# ---------- 2: fit and score on validation ----------
rows = []

for name, model in models.items():
    model.fit(train[FEATURES], train["gas_id"])

    metrics, matrix = evaluate_model(model, validation, FEATURES)

    rows.append({"model": name,
                 "split": "validation",
                 **metrics})

    matrixTable = pd.DataFrame(matrix,
                               index=["actual_ethanol", "actual_ethylene"],
                               columns=["predicted_ethanol", "predicted_ethylene"])
    matrixTable.to_csv(output_dir / (name + "_validation_confusion.csv"), index_label="actual_class")

report = pd.DataFrame(rows)

path = output_dir / "validation_model_comparison.csv"
report.to_csv(path, index=False)


# ---------- 3: print ----------
print("Selected tree depth: " + str(bestDepth) + "; selected KNN k: " + str(bestK))
print(report.to_string(index=False))
print("\nSaved:", path, "\nThese are source-validation results, not future-test results.")