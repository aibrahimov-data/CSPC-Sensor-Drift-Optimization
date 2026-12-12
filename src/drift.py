"""Sensor drift and stability lab
Measures sensor drift between batches and calculates stability scores.
Run: python <file>.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.knn import FEATURES as features, TARGET as target
from src.split import make_temporal_splits


# ---------- 1: setup ----------

project_root = Path(__file__).resolve().parents[1]

config = yaml.safe_load(
    (project_root / "config.yaml").read_text(encoding="utf-8")
)

low, high = config["dataset"]["concentration_range"]

df = pd.read_csv(
    project_root / "data" / "processed" / "ethanol_ethylene.csv"
)

parts = make_temporal_splits(df, config)

kept = len(df[df["concentration_ppmv"].between(low, high)])

print(
    "Observations inside " + str(low) + "-" + str(high) +
    " ppmv: " + str(kept) + " of " + str(len(df)) + "\n"
)


# ---------- 2: calculate drift for all batches ----------

dfRange = df[df["concentration_ppmv"].between(low, high)]
reference = parts["train"]
reference = reference[reference["concentration_ppmv"].between(low, high)]

grouped = reference.groupby(target)[features]
referenceMean = grouped.mean()
referenceStd = grouped.std().replace(0, np.nan)

rows = []

for (batch, gas), part in dfRange.groupby(["batch_id", target]):

    shift = (
        part[features].mean() - referenceMean.loc[gas]
    ) / referenceStd.loc[gas]

    sensorShift = shift.abs().groupby(
        lambda feature: (int(feature[1:]) - 1) // 8 + 1
    ).mean()

    for sensor, value in sensorShift.items():
        rows.append({
            "batch_id": batch,
            "gas_id": gas,
            "sensor_id": sensor,
            "mean_abs_shift": value,
            "n_observations": len(part),
        })

driftTable = pd.DataFrame(rows)


# ---------- 3: source-only sensor stability ----------

reference = parts["train"]
reference = reference[reference["concentration_ppmv"].between(low, high)]

comparison = parts["validation"]
comparison = comparison[
    comparison["concentration_ppmv"].between(low, high)
].assign(batch_id=45)

grouped = reference.groupby(target)[features]
referenceMean = grouped.mean()
referenceStd = grouped.std().replace(0, np.nan)

rows = []

for (batch, gas), part in comparison.groupby(["batch_id", target]):

    shift = (
        part[features].mean() - referenceMean.loc[gas]
    ) / referenceStd.loc[gas]

    sensorShift = shift.abs().groupby(
        lambda feature: (int(feature[1:]) - 1) // 8 + 1
    ).mean()

    for sensor, value in sensorShift.items():
        rows.append({
            "batch_id": batch,
            "gas_id": gas,
            "sensor_id": sensor,
            "mean_abs_shift": value,
            "n_observations": len(part),
        })

shifts = pd.DataFrame(rows)

# Average the shifts of both gases
score = shifts.groupby("sensor_id")["mean_abs_shift"].mean()

stability = score.rename("stability_score").reset_index()
stability["stability_rank"] = (
    stability["stability_score"].rank(method="first").astype(int)
)

stability = stability.sort_values("stability_rank").reset_index(drop=True)


# ---------- 4: save tables ----------

tables_dir = project_root / "results" / "tables"
figures_dir = project_root / "results" / "figures"

tables_dir.mkdir(parents=True, exist_ok=True)
figures_dir.mkdir(parents=True, exist_ok=True)

driftTable.to_csv(
    tables_dir / "sensor_drift_by_batch.csv", index=False
)

stability.to_csv(
    tables_dir / "sensor_stability.csv", index=False
)


# ---------- 5: drift heatmap ----------

vmax = np.nanpercentile(driftTable["mean_abs_shift"], 95)

fig, axes = plt.subplots(
    1, 2, figsize=(11, 5), sharey=True, layout="constrained"
)

#   (1) Ethanol
grid = (
    driftTable[driftTable["gas_id"] == 1]
    .pivot(index="sensor_id", columns="batch_id", values="mean_abs_shift")
    .reindex(index=range(1, 17), columns=range(1, 11))
)

image = axes[0].imshow(
    grid.to_numpy(), aspect="auto", cmap="viridis", vmin=0, vmax=vmax
)

axes[0].set_xticks(range(10))
axes[0].set_xticklabels(range(1, 11))
axes[0].set_yticks(range(16))
axes[0].set_yticklabels(range(1, 17))
axes[0].set_title("Ethanol")
axes[0].set_xlabel("Batch ID")


#   (2) Ethylene
grid = (
    driftTable[driftTable["gas_id"] == 2]
    .pivot(index="sensor_id", columns="batch_id", values="mean_abs_shift")
    .reindex(index=range(1, 17), columns=range(1, 11))
)

image = axes[1].imshow(
    grid.to_numpy(), aspect="auto", cmap="viridis", vmin=0, vmax=vmax
)

axes[1].set_xticks(range(10))
axes[1].set_xticklabels(range(1, 11))
axes[1].set_yticks(range(16))
axes[1].set_yticklabels(range(1, 17))
axes[1].set_title("Ethylene")
axes[1].set_xlabel("Batch ID")

axes[0].set_ylabel("Sensor ID")

fig.colorbar(
    image, ax=axes,
    label="Mean |standardized shift| (colour capped at 95th percentile)",
)

image_path = figures_dir / "sensor_drift_heatmap.png"

fig.savefig(image_path, dpi=200)
plt.close(fig)


# ---------- 6: print stability results ----------

print("Sensor stability (source only, rank 1 = most stable):")
print(stability.to_string(index=False))