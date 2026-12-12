"""
Lab: Sensor selection strategies
Rank the 16 sensors (importance, stability, hybrid), build the sensor subsets and plot the ranking.
Run: python sensors_select.py
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import brier_score_loss
from src.drift import stability_scores
from src.knn import FEATURES, TARGET, make_knn, select_k
from src.sensors import sensor_features
from src.split import make_temporal_splits


# ---------- setup ----------
project_root = Path(__file__).resolve().parents[1]

config = yaml.safe_load((project_root / "config.yaml").read_text(encoding="utf-8"))
low, high = config["dataset"]["concentration_range"]

df = pd.read_csv(project_root / "data" / "processed" / "ethanol_ethylene.csv")
parts = make_temporal_splits(df, config)

allSensors = list(range(1, 17))

criteria = {"all": "all 16 sensors (full array)",
            "random": "random sensors, seed = calibration sampling seed",
            "importance": "largest permutation importance (batches 1-3 fit, batches 4-5)",
            "stability": "smallest source-period shift (batches 4-5 vs 1-3)",
            "hybrid": "mean of importance rank and stability rank"}

rankColumns = {"importance": "importance_rank",
               "stability": "stability_rank",
               "hybrid": "hybrid_rank"}

tables_dir = project_root / "results" / "tables"
figures_dir = project_root / "results" / "figures"
tables_dir.mkdir(parents=True, exist_ok=True)
figures_dir.mkdir(parents=True, exist_ok=True)

# k is selected on the source validation data, as in knn.py
_, bestK = select_k(parts, FEATURES, config["models"]["knn"]["k_values"])


# ---------- 1: permutation importance ----------
train = parts["train"]
validation = parts["validation"]

model = make_knn(bestK)
model.fit(train[FEATURES], train[TARGET])

positive = list(model.classes_).index(2)
y_true = validation[TARGET]

nRepeats = 20
seed = 42

# baseline brier score
probability = model.predict_proba(validation[FEATURES])[:, positive]
baseline = brier_score_loss(y_true, probability, pos_label=2)
rng = np.random.default_rng(seed)

rows = []
for sensor in allSensors:
    columns = sensor_features([sensor])
    increases = []

    for _ in range(nRepeats):
        shuffled = validation[FEATURES].copy()
        order = rng.permutation(len(shuffled))
        shuffled[columns] = shuffled[columns].to_numpy()[order]

        probability = model.predict_proba(shuffled)[:, positive]
        increases.append(brier_score_loss(y_true, probability, pos_label=2) - baseline)

    rows.append({"sensor_id": sensor,
                 "importance_score": float(np.mean(increases)),
                 "importance_std": float(np.std(increases))})

importance = pd.DataFrame(rows)
importance["importance_rank"] = importance["importance_score"].rank(ascending=False, method="first").astype(int)
importance = importance.sort_values("importance_rank").reset_index(drop=True)


# ---------- 2: stability and hybrid ranking ----------
stability = stability_scores(parts, (low, high))

rankings = importance.merge(stability, on="sensor_id")
rankings["hybrid_score"] = 0.5 * rankings["importance_rank"] + 0.5 * rankings["stability_rank"]

# ties go to the more important sensor, then to the smaller sensor ID
order = rankings.sort_values(["hybrid_score", "importance_rank", "sensor_id"])
ranks = pd.Series(range(1, len(order) + 1), index=order.index)
rankings["hybrid_rank"] = ranks

rankings = rankings.sort_values("sensor_id").reset_index(drop=True)


# ---------- 3: selection table ----------
budgets = config["sensor_selection"]["budgets"]
seeds = config["recalibration"]["sampling_seeds"]

rows = []
for strategy in config["sensor_selection"]["strategies"]:
    for budget in budgets:
        # budget 16 is the full array, so only "all" is used there
        if strategy == "all" and budget != 16:
            continue
        if strategy != "all" and budget == 16:
            continue

        if strategy == "random":
            seedList = seeds
        else:
            seedList = [None]

        for s in seedList:
            if strategy == "all":
                sensors = list(allSensors)
            elif strategy == "random":
                rng = np.random.default_rng(s)
                chosen = rng.choice(allSensors, size=budget, replace=False)
                sensors = sorted(int(sensor) for sensor in chosen)
            else:
                best = rankings.sort_values(rankColumns[strategy]).head(budget)
                sensors = sorted(int(sensor) for sensor in best["sensor_id"])

            rows.append({"strategy": strategy,
                         "budget": budget,
                         "seed": s,
                         "sensor_ids": ";".join(str(x) for x in sensors),
                         "n_features": 8 * len(sensors),
                         "features": ";".join(sensor_features(sensors)),
                         "criterion": criteria[strategy]})

selection = pd.DataFrame(rows)
selection["seed"] = selection["seed"].astype("Int64")


# ---------- 4: save and plot ----------
rankings.to_csv(tables_dir / "sensor_rankings.csv", index=False)
selection.to_csv(tables_dir / "selected_sensors.csv", index=False)

fig, ax = plt.subplots(figsize=(6.5, 5))

ax.scatter(rankings["stability_score"], rankings["importance_score"], s=40)
for _, row in rankings.iterrows():
    ax.annotate(str(int(row["sensor_id"])), (row["stability_score"], row["importance_score"]),
                textcoords="offset points", xytext=(4, 4))

ax.set_xlabel("Stability score (lower = more stable)")
ax.set_ylabel("Importance (increase of Brier score when shuffled)")
ax.set_title("Sensor ranking, source batches only")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(figures_dir / "sensor_importance_vs_stability.png", dpi=200)
plt.close(fig)


# ---------- 5: print ----------
print("k used for importance:", bestK, "\n")
print("Sensor rankings (source only):")
print(rankings.sort_values("hybrid_rank").to_string(index=False))
print("\nSelected sensor subsets:")
print(selection[["strategy", "budget", "seed", "sensor_ids"]].to_string(index=False))