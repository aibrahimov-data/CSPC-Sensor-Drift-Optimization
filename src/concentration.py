"""Lab: Concentration sensitivity analysis
Checks if the classification results depend on the ethanol/ethylene concentration distributions.
Run: python -m src.concentration
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.tree import DecisionTreeClassifier

from src.drift import in_range
from src.knn import FEATURES, TARGET, make_knn, select_k
from src.split import make_temporal_splits


# ---------- 1: setup ----------
project_root = Path(__file__).resolve().parents[1]

config = yaml.safe_load((project_root / "config.yaml").read_text(encoding="utf-8"))
low, high = tuple(config["dataset"]["concentration_range"])
seed = config["project"]["random_seed"]

df = pd.read_csv(project_root / "data" / "processed" / "ethanol_ethylene.csv")
parts = make_temporal_splits(df, config)

#   k from the source validation data, same as knn.py
_, best_k = select_k(parts, FEATURES, config["models"]["knn"]["k_values"])

binEdges = [10, 50, 100, 200, 300]
conc = ["concentration_ppmv"]


# ---------- 2: concentration distribution ----------
binned = df.copy()
binned["conc_bin"] = pd.cut(binned["concentration_ppmv"], bins=binEdges, include_lowest=True)
binned["conc_bin"] = binned["conc_bin"].astype(str).replace("nan", "outside 10-300")

distribution = binned.groupby(["batch_id", TARGET, "conc_bin"]).size().rename("n_observations").reset_index()


# ---------- 3: data for the three conditions ----------
source = parts["source_train"]
future = parts["future_test"]
sourceInRange = in_range(source, low, high)
futureInRange = in_range(future, low, high)

#   matched: same number of ethanol and ethylene in every batch and bin
binned = futureInRange.copy()
binned["conc_bin"] = pd.cut(binned["concentration_ppmv"], bins=binEdges, include_lowest=True)
binned = binned.dropna(subset=["conc_bin"])

pieces = []
for _, group in binned.groupby(["batch_id", "conc_bin"], observed=True):
    counts = group[TARGET].value_counts()
    if len(counts) < 2:
        continue
    n = counts.min()
    for gas in (1, 2):
        pieces.append(group[group[TARGET] == gas].sample(n=n, random_state=seed))
matched = pd.concat(pieces)


# ---------- 4: sensitivity table ----------
rows = []

#   condition: all
#   (1) sensors only (KNN):
model = make_knn(best_k)
model.fit(source[FEATURES], source[TARGET])
for batch, test in future.groupby("batch_id"):
    if test[TARGET].nunique() < 2:
        bacc, f1 = np.nan, np.nan
    else:
        pred = model.predict(test[FEATURES])
        bacc = balanced_accuracy_score(test[TARGET], pred)
        f1 = f1_score(test[TARGET], pred, average="macro")
    rows.append({
        "condition": "all",
        "model": "sensors_only",
        "batch_id": batch,
        "n_ethanol": int((test[TARGET] == 1).sum()),
        "n_ethylene": int((test[TARGET] == 2).sum()),
        "balanced_accuracy": bacc,
        "macro_f1": f1,
    })

#   (2) concentration only (tree):
model = DecisionTreeClassifier(criterion="entropy", max_depth=3, random_state=0)
model.fit(source[conc], source[TARGET])
for batch, test in future.groupby("batch_id"):
    if test[TARGET].nunique() < 2:
        bacc, f1 = np.nan, np.nan
    else:
        pred = model.predict(test[conc])
        bacc = balanced_accuracy_score(test[TARGET], pred)
        f1 = f1_score(test[TARGET], pred, average="macro")
    rows.append({
        "condition": "all",
        "model": "concentration_only",
        "batch_id": batch,
        "n_ethanol": int((test[TARGET] == 1).sum()),
        "n_ethylene": int((test[TARGET] == 2).sum()),
        "balanced_accuracy": bacc,
        "macro_f1": f1,
    })


#   condition: common_range
#   (1) sensors only (KNN):
model = make_knn(best_k)
model.fit(sourceInRange[FEATURES], sourceInRange[TARGET])
for batch, test in futureInRange.groupby("batch_id"):
    if test[TARGET].nunique() < 2:
        bacc, f1 = np.nan, np.nan
    else:
        pred = model.predict(test[FEATURES])
        bacc = balanced_accuracy_score(test[TARGET], pred)
        f1 = f1_score(test[TARGET], pred, average="macro")
    rows.append({
        "condition": "common_range",
        "model": "sensors_only",
        "batch_id": batch,
        "n_ethanol": int((test[TARGET] == 1).sum()),
        "n_ethylene": int((test[TARGET] == 2).sum()),
        "balanced_accuracy": bacc,
        "macro_f1": f1,
    })

#   (2) concentration only (tree):
model = DecisionTreeClassifier(criterion="entropy", max_depth=3, random_state=0)
model.fit(sourceInRange[conc], sourceInRange[TARGET])
for batch, test in futureInRange.groupby("batch_id"):
    if test[TARGET].nunique() < 2:
        bacc, f1 = np.nan, np.nan
    else:
        pred = model.predict(test[conc])
        bacc = balanced_accuracy_score(test[TARGET], pred)
        f1 = f1_score(test[TARGET], pred, average="macro")
    rows.append({
        "condition": "common_range",
        "model": "concentration_only",
        "batch_id": batch,
        "n_ethanol": int((test[TARGET] == 1).sum()),
        "n_ethylene": int((test[TARGET] == 2).sum()),
        "balanced_accuracy": bacc,
        "macro_f1": f1,
    })


#   condition: matched
#   (1) sensors only (KNN):
model = make_knn(best_k)
model.fit(sourceInRange[FEATURES], sourceInRange[TARGET])
for batch, test in matched.groupby("batch_id"):
    if test[TARGET].nunique() < 2:
        bacc, f1 = np.nan, np.nan
    else:
        pred = model.predict(test[FEATURES])
        bacc = balanced_accuracy_score(test[TARGET], pred)
        f1 = f1_score(test[TARGET], pred, average="macro")
    rows.append({
        "condition": "matched",
        "model": "sensors_only",
        "batch_id": batch,
        "n_ethanol": int((test[TARGET] == 1).sum()),
        "n_ethylene": int((test[TARGET] == 2).sum()),
        "balanced_accuracy": bacc,
        "macro_f1": f1,
    })

#   (2) concentration only (tree):
model = DecisionTreeClassifier(criterion="entropy", max_depth=3, random_state=0)
model.fit(sourceInRange[conc], sourceInRange[TARGET])
for batch, test in matched.groupby("batch_id"):
    if test[TARGET].nunique() < 2:
        bacc, f1 = np.nan, np.nan
    else:
        pred = model.predict(test[conc])
        bacc = balanced_accuracy_score(test[TARGET], pred)
        f1 = f1_score(test[TARGET], pred, average="macro")
    rows.append({
        "condition": "matched",
        "model": "concentration_only",
        "batch_id": batch,
        "n_ethanol": int((test[TARGET] == 1).sum()),
        "n_ethylene": int((test[TARGET] == 2).sum()),
        "balanced_accuracy": bacc,
        "macro_f1": f1,
    })

sensitivity = pd.DataFrame(rows)


# ---------- 5: save tables ----------
tables_dir = project_root / "results" / "tables"
figures_dir = project_root / "results" / "figures"
tables_dir.mkdir(parents=True, exist_ok=True)
figures_dir.mkdir(parents=True, exist_ok=True)

distribution.to_csv(tables_dir / "concentration_distribution.csv", index=False)
sensitivity.to_csv(tables_dir / "concentration_sensitivity.csv", index=False)


# ---------- 6: figure ----------
fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True, layout="constrained")

#   panel 1: all
part = sensitivity[sensitivity["condition"] == "all"]
for model_name, group in part.groupby("model"):
    axes[0].plot(group["batch_id"], group["balanced_accuracy"], marker="o", label=model_name)
axes[0].axhline(0.5, color="gray", linestyle="--", linewidth=1)
axes[0].set_title("all")
axes[0].set_xlabel("Batch ID")
axes[0].set_xticks([6, 7, 8, 9, 10])
axes[0].grid(alpha=0.3)

#   panel 2: common_range
part = sensitivity[sensitivity["condition"] == "common_range"]
for model_name, group in part.groupby("model"):
    axes[1].plot(group["batch_id"], group["balanced_accuracy"], marker="o", label=model_name)
axes[1].axhline(0.5, color="gray", linestyle="--", linewidth=1)
axes[1].set_title("common_range")
axes[1].set_xlabel("Batch ID")
axes[1].set_xticks([6, 7, 8, 9, 10])
axes[1].grid(alpha=0.3)

#   panel 3: matched
part = sensitivity[sensitivity["condition"] == "matched"]
for model_name, group in part.groupby("model"):
    axes[2].plot(group["batch_id"], group["balanced_accuracy"], marker="o", label=model_name)
axes[2].axhline(0.5, color="gray", linestyle="--", linewidth=1)
axes[2].set_title("matched")
axes[2].set_xlabel("Batch ID")
axes[2].set_xticks([6, 7, 8, 9, 10])
axes[2].grid(alpha=0.3)

axes[0].set_ylabel("Balanced accuracy")
axes[0].legend()
fig.savefig(figures_dir / "concentration_sensitivity.png", dpi=200)
plt.close(fig)


# ---------- 7: print ----------
print("k used:", best_k)
print()
print(sensitivity.round(3).to_string(index=False))