"""
Lab: Decision Tree on gas sensor data
Fit decision trees with different depths, pick the best one on validation and plot it.
Run: python decision_tree.py
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import balanced_accuracy_score, f1_score
from src.split import make_temporal_splits


# ---------- setup ----------
FEATURES = ["f" + str(i).zfill(3) for i in range(1, 129)]
TARGET = "gas_id"

project_root = Path(__file__).resolve().parents[1]

config = yaml.safe_load((project_root / "config.yaml").read_text(encoding="utf-8"))
df = pd.read_csv(project_root / "data/processed/ethanol_ethylene.csv")

parts = make_temporal_splits(df, config)

depths = config["models"]["decision_tree"]["max_depth_values"]
seed = config["project"]["random_seed"]

train = parts["train"]
validation = parts["validation"]


# ---------- 1: choose depth on validation ----------
rows = []
bestScore = -1.0
bestDepth = None

# order of depths: 2, 3, 5, 8, None
# first one stays if scores are equal
for depth in depths:
    model = DecisionTreeClassifier(criterion="entropy", max_depth=depth, random_state=seed)
    model.fit(train[FEATURES], train[TARGET])

    trainPred = model.predict(train[FEATURES])
    valPred = model.predict(validation[FEATURES])

    trainBA = balanced_accuracy_score(train[TARGET], trainPred)
    valBA = balanced_accuracy_score(validation[TARGET], valPred)
    valF1 = f1_score(validation[TARGET], valPred, average="macro", labels=[1, 2], zero_division=0)

    rows.append({"max_depth": "None" if depth is None else str(depth),
                 "train_ba": trainBA,
                 "validation_ba": valBA,
                 "validation_macro_f1": valF1})

    if valBA > bestScore:
        bestScore = valBA
        bestDepth = depth

table = pd.DataFrame(rows)


# ---------- 2: save table ----------
tables_dir = project_root / "results/tables"
figures_dir = project_root / "results/figures"
tables_dir.mkdir(parents=True, exist_ok=True)
figures_dir.mkdir(parents=True, exist_ok=True)

csv_path = tables_dir / "decision_tree_validation.csv"
table.to_csv(csv_path, index=False)

print(table.to_string(index=False))
print("\nSelected depth:", bestDepth)
print("Selection: highest validation BA; first candidate on ties.")


# ---------- 3: final model on source train ----------
source = parts["source_train"]

finalModel = DecisionTreeClassifier(criterion="entropy", max_depth=bestDepth, random_state=seed)
finalModel.fit(source[FEATURES], source[TARGET])

plt.figure(figsize=(18, 9))
plot_tree(finalModel, feature_names=FEATURES, class_names=["Ethanol", "Ethylene"],
          filled=True, rounded=True, max_depth=3, fontsize=8)
plt.title("Source-trained Decision Tree: display limited to depth 3")
plt.tight_layout()

image_path = figures_dir / "decision_tree.png"
plt.savefig(image_path, dpi=160)
plt.close()

print("Final source training rows:", len(source))
print("Saved:", csv_path)
print("Saved:", image_path)