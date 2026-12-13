"""Lab: Pareto analysis of the sensor-calibration frontier
Marks the settings (sensors, new labels, balanced accuracy) that no other setting beats.
Run: python -m src.pareto
"""

from pathlib import Path
import pandas as pd

keys = ["batch_id", "model", "strategy", "n_sensors", "sensor_ids", "seed", "calibration_per_class"]
summaryColumns = keys + ["n_labels", "mean_balanced_accuracy", "std_balanced_accuracy", "n_seeds"]


# ---------- 1: average the repeat runs (test imports this) ----------
def build_summary(table):
    needed = set(keys) | {"sampling_seed", "n_calibration_samples", "balanced_accuracy"}

    if not isinstance(table, pd.DataFrame):
        raise ValueError("Frontier results must be a pandas DataFrame.")
    if not needed.issubset(table.columns):
        raise ValueError("Frontier results are missing required columns.")
    if table.empty:
        raise ValueError("Frontier results are empty.")

    scores = table["balanced_accuracy"]
    if scores.isna().any() or not scores.between(0, 1).all():
        raise ValueError("Balanced accuracy must be between 0 and 1.")

    #   rows without a seed are kept
    table = table.copy()
    table["seed"] = table["seed"].fillna("").astype(str)

    grouped = table.groupby(keys)

    summary = grouped.agg(
        n_labels=("n_calibration_samples", "max"),
        mean_balanced_accuracy=("balanced_accuracy", "mean"),
        std_balanced_accuracy=("balanced_accuracy", "std"),
        n_seeds=("sampling_seed", "nunique"),
    ).reset_index()

    labels_per_budget = grouped["n_calibration_samples"].nunique()
    if (labels_per_budget != 1).any():
        raise ValueError("A setting has more than one label count.")

    return summary[summaryColumns]


# ---------- 2: mark the pareto points of one batch + model (test imports this) ----------
def mark_pareto(points):
    if points.empty:
        raise ValueError("No settings to compare.")

    result = points.copy()
    flags = []
    counts = []

    sensors = points["n_sensors"]
    labels = points["n_labels"]
    scores = points["mean_balanced_accuracy"]

    for _, point in points.iterrows():
        #   dominated = nothing worse on all three and something strictly better
        uses_no_more = (sensors <= point["n_sensors"]) & (labels <= point["n_labels"]) & (scores >= point["mean_balanced_accuracy"])
        strictly_better = (sensors < point["n_sensors"]) | (labels < point["n_labels"]) | (scores > point["mean_balanced_accuracy"])

        dominators = int((uses_no_more & strictly_better).sum())

        counts.append(dominators)
        flags.append(dominators == 0)

    result["on_pareto"] = flags
    result["n_dominators"] = counts

    return result


# ---------- 3: every batch and model (test imports this) ----------
def pareto_table(table):
    summary = build_summary(table)

    frames = []
    for _, group in summary.groupby(["batch_id", "model"]):
        frames.append(mark_pareto(group.reset_index(drop=True)))

    result = pd.concat(frames, ignore_index=True)
    result = result.sort_values(["batch_id", "model", "n_sensors", "n_labels", "mean_balanced_accuracy"],
                                ascending=[True, True, True, True, False]).reset_index(drop=True)

    return result


# ---------- 4: run ----------
if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    tables = root / "results" / "tables"

    source = tables / "frontier_performance.csv"
    if not source.exists():
        raise SystemExit("Run python -m src.frontier first.")

    table = pd.read_csv(source, dtype={"seed": str})

    result = pareto_table(table)
    result.to_csv(tables / "frontier_pareto.csv", index=False)

    frontier = result[result["on_pareto"]]
    columns = ["batch_id", "model", "strategy", "n_sensors", "n_labels", "mean_balanced_accuracy"]

    print(len(result), "settings,", len(frontier), "on the frontier")
    print()
    print(frontier[columns].round(4).to_string(index=False))
    print("\nSaved results/tables/frontier_pareto.csv")