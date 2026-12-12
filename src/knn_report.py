"""
Lab: KNN overfitting / underfitting report
Plot train vs validation balanced accuracy for each k and report recall per gas on validation.
Run: python knn_report.py
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from sklearn.metrics import confusion_matrix, recall_score
from src.knn import FEATURES, TARGET, make_knn, select_k
from src.split import make_temporal_splits


# ---------- setup ----------
project_root = Path(__file__).resolve().parents[1]

config = yaml.safe_load((project_root / "config.yaml").read_text(encoding="utf-8"))
k_values = config["models"]["knn"]["k_values"]

df = pd.read_csv(project_root / "data" / "processed" / "ethanol_ethylene.csv")
parts = make_temporal_splits(df, config)

table, bestK = select_k(parts, FEATURES, k_values)

figures_dir = project_root / "results" / "figures"
tables_dir = project_root / "results" / "tables"
figures_dir.mkdir(parents=True, exist_ok=True)
tables_dir.mkdir(parents=True, exist_ok=True)


# ---------- 1: k curve ----------
curve = table.pivot(index="k", columns="split", values="balanced_accuracy")

fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(curve.index, curve["train"], marker="o", label="Train (batches 1-3)")
ax.plot(curve.index, curve["validation"], marker="s", label="Validation (batches 4-5)")
ax.axvline(bestK, color="gray", linestyle="--", label="Selected k = " + str(bestK))
ax.set_xlabel("Number of neighbors (k)")
ax.set_ylabel("Balanced accuracy")
ax.set_title("KNN: training vs validation performance")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(figures_dir / "knn_k_curve.png", dpi=200)
plt.close(fig)


# ---------- 2: validation report ----------
train = parts["train"]
validation = parts["validation"]

model = make_knn(bestK)
model.fit(train[FEATURES], train[TARGET])
predictions = model.predict(validation[FEATURES])

labels = [1, 2]
gasNames = {1: "Ethanol", 2: "Ethylene"}

matrix = confusion_matrix(validation[TARGET], predictions, labels=labels)
recalls = recall_score(validation[TARGET], predictions, labels=labels, average=None)

names = [gasNames[label] for label in labels]
matrix_df = pd.DataFrame(matrix,
                         index=["true_" + name for name in names],
                         columns=["pred_" + name for name in names])
recall_df = pd.DataFrame({"gas": names,
                          "n_validation": matrix.sum(axis=1),
                          "recall": recalls})

recall_df.to_csv(tables_dir / "knn_validation_recall.csv", index=False)


# ---------- 3: print ----------
print("Selected k:", bestK, "\n")
print("Confusion matrix (validation):")
print(matrix_df, "\n")
print("Recall per gas (validation):")
print(recall_df.to_string(index=False))