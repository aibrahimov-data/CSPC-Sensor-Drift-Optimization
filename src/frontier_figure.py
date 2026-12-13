"""Lab: Frontier figure
Plots balanced accuracy against the number of new labels, one panel per target batch and model.
Run: python -m src.frontier_figure
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sensorCounts = (4, 8, 16)
modelNames = ("knn", "decision_tree", "dummy")
modelTitles = {"knn": "KNN", "decision_tree": "Decision Tree", "dummy": "Dummy"}
colours = {4: "#d95f02", 8: "#1b9e77", 16: "#7570b3"}


# ---------- 1: plot function (the test imports this) ----------
def plot_frontier(table, path):
    needed = {"batch_id", "model", "n_sensors", "n_labels", "mean_balanced_accuracy"}

    if not needed.issubset(table.columns):
        raise ValueError("Pareto table needs batch_id, model, n_sensors, n_labels and mean_balanced_accuracy.")
    if table.empty:
        raise ValueError("The Pareto table is empty.")

    batches = sorted(table["batch_id"].unique())
    models = [m for m in modelNames if m in set(table["model"])]

    if not models:
        raise ValueError("No known model names in the table.")

    figure, axes = plt.subplots(len(batches), len(models), figsize=(4.2*len(models), 3.3*len(batches)),
                                sharex=True, sharey=True, squeeze=False)

    for row, batch in enumerate(batches):
        for column, model in enumerate(models):
            panel = axes[row][column]

            cell = table[(table["batch_id"] == batch) & (table["model"] == model)]

            #   one line per sensor budget
            for sensors in sensorCounts:
                part = cell[cell["n_sensors"] == sensors]
                if part.empty:
                    continue

                stats = part.groupby("n_labels")["mean_balanced_accuracy"].agg(["mean", "min", "max", "count"])

                panel.plot(stats.index, stats["mean"], marker="o", color=colours[sensors], label=str(sensors) + " sensors")

                #   band = min to max over the subsets
                if (stats["count"] > 1).any():
                    panel.fill_between(stats.index, stats["min"], stats["max"], color=colours[sensors], alpha=0.15, linewidth=0)

            if row == 0:
                panel.set_title(modelTitles[model])
            if column == 0:
                panel.set_ylabel("Batch " + str(batch) + "\nMean balanced accuracy")
            if row == len(batches) - 1:
                panel.set_xlabel("New labeled measurements")

            panel.set_xticks([0, 10, 20, 40])
            panel.set_xlim(-2, 42)
            panel.set_ylim(0.4, 1.05)
            panel.grid(alpha=0.3)

    handles, labels = axes[0][0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
    figure.suptitle("Sensor-calibration frontier, locked test")
    figure.tight_layout(rect=(0, 0.05, 1, 0.97))

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    figure.savefig(path, dpi=160)
    plt.close(figure)

    return path


# ---------- 2: run ----------
if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    tables = root / "results" / "tables"
    figures = root / "results" / "figures"

    source = tables / "frontier_pareto.csv"
    if not source.exists():
        raise SystemExit("Run python -m src.pareto first.")

    table = pd.read_csv(source)
    path = plot_frontier(table, figures / "frontier_performance.png")

    print("Saved", path.relative_to(root))