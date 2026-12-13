"""Lab: Temporal drift and sensor stability
Standardized mean shift of every sensor per batch and gas, plus source-only stability scores.
Run: python -m src.drift
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.knn import FEATURES, TARGET
from src.split import make_temporal_splits


# ---------- 1: functions (selection.py and the tests import these) ----------
def sensor_of_feature(feature_name):   return (int(feature_name[1:]) - 1) // 8 + 1     # f001-f008 -> sensor 1
def in_range(df, low, high):           return df[df["concentration_ppmv"].between(low, high)]


def compute_shifts(df, reference):
    grouped = reference.groupby(TARGET)[FEATURES]
    reference_mean = grouped.mean()
    reference_std = grouped.std().replace(0, np.nan)

    rows = []
    for (batch, gas), part in df.groupby(["batch_id", TARGET]):
        shift = (part[FEATURES].mean() - reference_mean.loc[gas]) / reference_std.loc[gas]
        sensor_shift = shift.abs().groupby(sensor_of_feature).mean()

        for sensor, value in sensor_shift.items():
            rows.append({
                "batch_id": batch,
                "gas_id": gas,
                "sensor_id": sensor,
                "mean_abs_shift": value,
                "n_observations": len(part),
            })

    return pd.DataFrame(rows)


def stability_scores(parts, concentration_range):
    low, high = concentration_range

    #   batches 4-5 (pooled) against batches 1-3, lower score = more stable
    reference = in_range(parts["train"], low, high)
    comparison = in_range(parts["validation"], low, high).assign(batch_id=45)

    shifts = compute_shifts(comparison, reference)

    #   mean over the two gases
    score = shifts.groupby("sensor_id")["mean_abs_shift"].mean()

    result = score.rename("stability_score").reset_index()
    result["stability_rank"] = result["stability_score"].rank(method="first").astype(int)

    return result.sort_values("stability_rank").reset_index(drop=True)


# ---------- 2: run ----------
if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]

    config = yaml.safe_load((project_root / "config.yaml").read_text(encoding="utf-8"))
    low, high = config["dataset"]["concentration_range"]

    df = pd.read_csv(project_root / "data" / "processed" / "ethanol_ethylene.csv")
    parts = make_temporal_splits(df, config)

    kept = len(in_range(df, low, high))
    print("Observations inside", str(low) + "-" + str(high), "ppmv:", kept, "of", len(df))
    print()

    #   drift table for all batches, reference = batches 1-3
    drift_table = compute_shifts(in_range(df, low, high), in_range(parts["train"], low, high))

    #   stability scores (source only)
    stability = stability_scores(parts, (low, high))

    tables_dir = project_root / "results" / "tables"
    figures_dir = project_root / "results" / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    drift_table.to_csv(tables_dir / "sensor_drift_by_batch.csv", index=False)
    stability.to_csv(tables_dir / "sensor_stability.csv", index=False)


    # ---------- 3: heatmap ----------
    vmax = np.nanpercentile(drift_table["mean_abs_shift"], 95)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True, layout="constrained")

    #   panel 1: ethanol
    grid = (drift_table[drift_table["gas_id"] == 1]
            .pivot(index="sensor_id", columns="batch_id", values="mean_abs_shift")
            .reindex(index=range(1, 17), columns=range(1, 11)))
    image = axes[0].imshow(grid.to_numpy(), aspect="auto", cmap="viridis", vmin=0, vmax=vmax)
    axes[0].set_xticks(range(10))
    axes[0].set_xticklabels(range(1, 11))
    axes[0].set_yticks(range(16))
    axes[0].set_yticklabels(range(1, 17))
    axes[0].set_title("Ethanol")
    axes[0].set_xlabel("Batch ID")

    #   panel 2: ethylene
    grid = (drift_table[drift_table["gas_id"] == 2]
            .pivot(index="sensor_id", columns="batch_id", values="mean_abs_shift")
            .reindex(index=range(1, 17), columns=range(1, 11)))
    image = axes[1].imshow(grid.to_numpy(), aspect="auto", cmap="viridis", vmin=0, vmax=vmax)
    axes[1].set_xticks(range(10))
    axes[1].set_xticklabels(range(1, 11))
    axes[1].set_yticks(range(16))
    axes[1].set_yticklabels(range(1, 17))
    axes[1].set_title("Ethylene")
    axes[1].set_xlabel("Batch ID")

    axes[0].set_ylabel("Sensor ID")
    fig.colorbar(image, ax=axes, label="Mean |standardized shift| (colour capped at 95th percentile)")
    fig.savefig(figures_dir / "sensor_drift_heatmap.png", dpi=200)
    plt.close(fig)

    print("Sensor stability (source only, rank 1 = most stable):")
    print(stability.to_string(index=False))