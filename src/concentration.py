"""Concentration sensitivity lab
Checks how concentration differences affect ethanol and ethylene classification.
Run: python <file>.py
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

config = yaml.safe_load(
    (project_root / "config.yaml").read_text(encoding="utf-8")
)

concentrationRange = tuple(config["dataset"]["concentration_range"])
seed = config["project"]["random_seed"]

features = FEATURES
concentration = ["concentration_ppmv"]
binEdges = [10, 50, 100, 200, 300]

df = pd.read_csv(project_root / "data" / "processed" / "ethanol_ethylene.csv")
parts = make_temporal_splits(df, config)

# Select k using the source validation data
_, k = select_k(parts, features, config["models"]["knn"]["k_values"])


# ---------- 2: concentration distribution ----------

binned = df.copy()
binned["conc_bin"] = pd.cut(
    binned["concentration_ppmv"], bins=binEdges, include_lowest=True
)
binned["conc_bin"] = binned["conc_bin"].astype(str).replace("nan", "outside 10-300")

distribution = (
    binned.groupby(["batch_id", TARGET, "conc_bin"])
    .size()
    .rename("n_observations")
    .reset_index()
)


# ---------- 3: prepare data for each condition ----------

low, high = concentrationRange

source = parts["source_train"]
future = parts["future_test"]

sourceInRange = in_range(source, low, high)
futureInRange = in_range(future, low, high)


# ---------- 4: match concentration levels ----------

binned = futureInRange.copy()
binned["conc_bin"] = pd.cut(
    binned["concentration_ppmv"], bins=binEdges, include_lowest=True
)
binned = binned.dropna(subset=["conc_bin"])

matchedParts = []

for _, group in binned.groupby(["batch_id", "conc_bin"], observed=True):

    counts = group[TARGET].value_counts()

    if len(counts) < 2:
        continue

    n = counts.min()

    # Same number of both gases
    for gas in (1, 2):
        matchedParts.append(
            group[group[TARGET] == gas].sample(n=n, random_state=seed)
        )

if not matchedParts:
    matchedFuture = futureInRange.iloc[0:0]
else:
    matchedFuture = pd.concat(matchedParts)


# ---------- 5: all observations ----------

rows = []

#   (1) sensors only
fit_data = source
test_data = future

model = make_knn(k)
model.fit(fit_data[features], fit_data[TARGET])

for batch, test in test_data.groupby("batch_id"):

    if test[TARGET].nunique() < 2:
        balanced_accuracy = np.nan
        macro_f1 = np.nan
    else:
        predictions = model.predict(test[features])
        balanced_accuracy = balanced_accuracy_score(test[TARGET], predictions)
        macro_f1 = f1_score(test[TARGET], predictions, average="macro")

    rows.append({
        "condition": "all",
        "model": "sensors_only",
        "batch_id": batch,
        "n_ethanol": int((test[TARGET] == 1).sum()),
        "n_ethylene": int((test[TARGET] == 2).sum()),
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": macro_f1,
    })


#   (2) concentration only
model = DecisionTreeClassifier(
    criterion="entropy", max_depth=3, random_state=0
)
model.fit(fit_data[concentration], fit_data[TARGET])

for batch, test in test_data.groupby("batch_id"):

    if test[TARGET].nunique() < 2:
        balanced_accuracy = np.nan
        macro_f1 = np.nan
    else:
        predictions = model.predict(test[concentration])
        balanced_accuracy = balanced_accuracy_score(test[TARGET], predictions)
        macro_f1 = f1_score(test[TARGET], predictions, average="macro")

    rows.append({
        "condition": "all",
        "model": "concentration_only",
        "batch_id": batch,
        "n_ethanol": int((test[TARGET] == 1).sum()),
        "n_ethylene": int((test[TARGET] == 2).sum()),
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": macro_f1,
    })


# ---------- 6: common concentration range ----------

fit_data = sourceInRange
test_data = futureInRange

#   (1) sensors only
model = make_knn(k)
model.fit(fit_data[features], fit_data[TARGET])

for batch, test in test_data.groupby("batch_id"):

    if test[TARGET].nunique() < 2:
        balanced_accuracy = np.nan
        macro_f1 = np.nan
    else:
        predictions = model.predict(test[features])
        balanced_accuracy = balanced_accuracy_score(test[TARGET], predictions)
        macro_f1 = f1_score(test[TARGET], predictions, average="macro")

    rows.append({
        "condition": "common_range",
        "model": "sensors_only",
        "batch_id": batch,
        "n_ethanol": int((test[TARGET] == 1).sum()),
        "n_ethylene": int((test[TARGET] == 2).sum()),
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": macro_f1,
    })


#   (2) concentration only
model = DecisionTreeClassifier(
    criterion="entropy", max_depth=3, random_state=0
)
model.fit(fit_data[concentration], fit_data[TARGET])

for batch, test in test_data.groupby("batch_id"):

    if test[TARGET].nunique() < 2:
        balanced_accuracy = np.nan
        macro_f1 = np.nan
    else:
        predictions = model.predict(test[concentration])
        balanced_accuracy = balanced_accuracy_score(test[TARGET], predictions)
        macro_f1 = f1_score(test[TARGET], predictions, average="macro")

    rows.append({
        "condition": "common_range",
        "model": "concentration_only",
        "batch_id": batch,
        "n_ethanol": int((test[TARGET] == 1).sum()),
        "n_ethylene": int((test[TARGET] == 2).sum()),
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": macro_f1,
    })


# ---------- 7: matched concentration levels ----------

fit_data = sourceInRange
test_data = matchedFuture

#   (1) sensors only
model = make_knn(k)
model.fit(fit_data[features], fit_data[TARGET])

for batch, test in test_data.groupby("batch_id"):

    if test[TARGET].nunique() < 2:
        balanced_accuracy = np.nan
        macro_f1 = np.nan
    else:
        predictions = model.predict(test[features])
        balanced_accuracy = balanced_accuracy_score(test[TARGET], predictions)
        macro_f1 = f1_score(test[TARGET], predictions, average="macro")

    rows.append({
        "condition": "matched",
        "model": "sensors_only",
        "batch_id": batch,
        "n_ethanol": int((test[TARGET] == 1).sum()),
        "n_ethylene": int((test[TARGET] == 2).sum()),
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": macro_f1,
    })


#   (2) concentration only
model = DecisionTreeClassifier(
    criterion="entropy", max_depth=3, random_state=0
)
model.fit(fit_data[concentration], fit_data[TARGET])

for batch, test in test_data.groupby("batch_id"):

    if test[TARGET].nunique() < 2:
        balanced_accuracy = np.nan
        macro_f1 = np.nan
    else:
        predictions = model.predict(test[concentration])
        balanced_accuracy = balanced_accuracy_score(test[TARGET], predictions)
        macro_f1 = f1_score(test[TARGET], predictions, average="macro")

    rows.append({
        "condition": "matched",
        "model": "concentration_only",
        "batch_id": batch,
        "n_ethanol": int((test[TARGET] == 1).sum()),
        "n_ethylene": int((test[TARGET] == 2).sum()),
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": macro_f1,
    })


# ---------- 8: save sensitivity results ----------

sensitivity = pd.DataFrame(rows)

tables_dir = project_root / "results" / "tables"
figures_dir = project_root / "results" / "figures"

tables_dir.mkdir(parents=True, exist_ok=True)
figures_dir.mkdir(parents=True, exist_ok=True)

distribution.to_csv(
    tables_dir / "concentration_distribution.csv", index=False
)
sensitivity.to_csv(
    tables_dir / "concentration_sensitivity.csv", index=False
)


# ---------- 9: plot balanced accuracy ----------

fig, axes = plt.subplots(
    1, 3, figsize=(13, 4), sharey=True, layout="constrained"
)

#   (1) all observations
part = sensitivity[sensitivity["condition"] == "all"]

for model_name, group in part.groupby("model"):
    axes[0].plot(
        group["batch_id"], group["balanced_accuracy"],
        marker="o", label=model_name
    )

axes[0].axhline(0.5, color="gray", linestyle="--", linewidth=1)
axes[0].set_title("all")
axes[0].set_xlabel("Batch ID")
axes[0].set_xticks([6, 7, 8, 9, 10])
axes[0].grid(alpha=0.3)


#   (2) common range
part = sensitivity[sensitivity["condition"] == "common_range"]

for model_name, group in part.groupby("model"):
    axes[1].plot(
        group["batch_id"], group["balanced_accuracy"],
        marker="o", label=model_name
    )

axes[1].axhline(0.5, color="gray", linestyle="--", linewidth=1)
axes[1].set_title("common_range")
axes[1].set_xlabel("Batch ID")
axes[1].set_xticks([6, 7, 8, 9, 10])
axes[1].grid(alpha=0.3)


#   (3) matched levels
part = sensitivity[sensitivity["condition"] == "matched"]

for model_name, group in part.groupby("model"):
    axes[2].plot(
        group["batch_id"], group["balanced_accuracy"],
        marker="o", label=model_name
    )

axes[2].axhline(0.5, color="gray", linestyle="--", linewidth=1)
axes[2].set_title("matched")
axes[2].set_xlabel("Batch ID")
axes[2].set_xticks([6, 7, 8, 9, 10])
axes[2].grid(alpha=0.3)

axes[0].set_ylabel("Balanced accuracy")
axes[0].legend()

fig.savefig(figures_dir / "concentration_sensitivity.png", dpi=200)
plt.close(fig)


# ---------- 10: print results ----------

print("k used: " + str(k) + "\n")
print(sensitivity.round(3).to_string(index=False))