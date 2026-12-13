"""Frontier figure: performance against the number of new labels.

One panel for each target batch and model. Each line is one sensor
budget (4, 8 or 16 sensors).

Line = mean balanced accuracy across the sensor subsets at that sensor
count. The shaded band is the smallest to largest subset value, so the
spread between subsets stays visible.

The score comes from the locked test. A random subset has one seed only,
so its value is one draw, not a five-seed mean.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

SENSOR_COUNTS = (4, 8, 16)
MODELS = ("knn", "decision_tree", "dummy")
MODEL_TITLES = {
    "knn": "KNN",
    "decision_tree": "Decision Tree",
    "dummy": "Dummy",
}
COLOURS = {
    4: "#d95f02",
    8: "#1b9e77",
    16: "#7570b3",
}


def plot_frontier(table, path):
    """Draw the panels and save the PNG."""
    needed = {
        "batch_id",
        "model",
        "n_sensors",
        "n_labels",
        "mean_balanced_accuracy",
    }

    if not needed.issubset(table.columns):
        raise ValueError(
            "Pareto table needs batch_id, model, n_sensors, "
            "n_labels and mean_balanced_accuracy."
        )

    if table.empty:
        raise ValueError("The Pareto table is empty.")

    batches = sorted(table["batch_id"].unique())
    models = [m for m in MODELS if m in set(table["model"])]

    if not models:
        raise ValueError("No known model names in the table.")

    figure, axes = plt.subplots(
        len(batches),
        len(models),
        figsize=(4.2 * len(models), 3.3 * len(batches)),
        sharex=True,
        sharey=True,
        squeeze=False,
    )

    for row, batch in enumerate(batches):
        for column, model in enumerate(models):
            panel = axes[row][column]

            cell = table[
                (table["batch_id"] == batch)
                & (table["model"] == model)
            ]

            for sensors in SENSOR_COUNTS:
                part = cell[cell["n_sensors"] == sensors]

                if part.empty:
                    continue

                stats = part.groupby("n_labels")[
                    "mean_balanced_accuracy"
                ].agg(["mean", "min", "max", "count"])

                panel.plot(
                    stats.index,
                    stats["mean"],
                    marker="o",
                    color=COLOURS[sensors],
                    label=f"{sensors} sensors",
                )

                if (stats["count"] > 1).any():
                    panel.fill_between(
                        stats.index,
                        stats["min"],
                        stats["max"],
                        color=COLOURS[sensors],
                        alpha=0.15,
                        linewidth=0,
                    )

            if row == 0:
                panel.set_title(MODEL_TITLES[model])

            if column == 0:
                panel.set_ylabel(
                    f"Batch {batch}\nMean balanced accuracy"
                )

            if row == len(batches) - 1:
                panel.set_xlabel("New labeled measurements")

            panel.set_xticks([0, 10, 20, 40])
            panel.set_xlim(-2, 42)
            panel.set_ylim(0.4, 1.05)
            panel.grid(alpha=0.3)

    handles, labels = axes[0][0].get_legend_handles_labels()

    figure.legend(
        handles,
        labels,
        loc="lower center",
        ncol=len(labels),
        frameon=False,
    )

    figure.suptitle(
        "Sensor-calibration frontier, locked test"
    )

    figure.tight_layout(rect=(0, 0.05, 1, 0.97))

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    figure.savefig(path, dpi=160)
    plt.close(figure)

    return path


def main():
    root = Path(__file__).resolve().parents[1]
    tables = root / "results" / "tables"
    figures = root / "results" / "figures"

    source = tables / "frontier_pareto.csv"

    if not source.exists():
        raise SystemExit(
            "Run python -m src.pareto first."
        )

    table = pd.read_csv(source)

    path = plot_frontier(
        table,
        figures / "frontier_performance.png",
    )

    print(f"Saved {path.relative_to(root)}")


if __name__ == "__main__":
    main()
