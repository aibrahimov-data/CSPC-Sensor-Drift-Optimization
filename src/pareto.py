"""Pareto analysis of the sensor-calibration frontier.

A setting is on the Pareto frontier when no other setting uses fewer
sensors, uses fewer new labels, and scores at least as well, while being
strictly better in at least one of the three.

Lower cost is better (fewer sensors, fewer new labels).
Higher mean balanced accuracy is better.

The result is descriptive. It shows how the settings trade off on the
locked test. It does not prove how they will behave on new data.
"""

from pathlib import Path

import pandas as pd

KEYS = [
    "batch_id",
    "model",
    "strategy",
    "n_sensors",
    "sensor_ids",
    "seed",
    "calibration_per_class",
]

SUMMARY_COLUMNS = KEYS + [
    "n_labels",
    "mean_balanced_accuracy",
    "std_balanced_accuracy",
    "n_seeds",
]


def build_summary(table):
    """Average the repeat runs and give each setting one score.

    Input: frontier_performance.csv as a DataFrame.
    Output: one row per setting, with mean and std over the seeds.
    """
    needed = set(KEYS) | {
        "sampling_seed",
        "n_calibration_samples",
        "balanced_accuracy",
    }

    if not isinstance(table, pd.DataFrame):
        raise ValueError("Frontier results must be a pandas DataFrame.")

    if not needed.issubset(table.columns):
        raise ValueError(
            "Frontier results are missing required columns."
        )

    if table.empty:
        raise ValueError("Frontier results are empty.")

    scores = table["balanced_accuracy"]

    if scores.isna().any() or not scores.between(0, 1).all():
        raise ValueError(
            "Balanced accuracy must be between 0 and 1."
        )

    # Non-random rows have no seed. Keep them instead of dropping them.
    table = table.copy()
    table["seed"] = table["seed"].fillna("").astype(str)

    grouped = table.groupby(KEYS)

    summary = grouped.agg(
        n_labels=("n_calibration_samples", "max"),
        mean_balanced_accuracy=("balanced_accuracy", "mean"),
        std_balanced_accuracy=("balanced_accuracy", "std"),
        n_seeds=("sampling_seed", "nunique"),
    ).reset_index()

    labels_per_budget = grouped["n_calibration_samples"].nunique()

    if (labels_per_budget != 1).any():
        raise ValueError(
            "A setting has more than one label count."
        )

    return summary[SUMMARY_COLUMNS]


def mark_pareto(points):
    """Add on_pareto and n_dominators to one set of settings.

    Input: rows that share a batch and a model.
    """
    if points.empty:
        raise ValueError("No settings to compare.")

    result = points.copy()
    flags = []
    counts = []

    sensors = points["n_sensors"]
    labels = points["n_labels"]
    scores = points["mean_balanced_accuracy"]

    for _, point in points.iterrows():
        uses_no_more = (
            (sensors <= point["n_sensors"])
            & (labels <= point["n_labels"])
            & (scores >= point["mean_balanced_accuracy"])
        )

        strictly_better = (
            (sensors < point["n_sensors"])
            | (labels < point["n_labels"])
            | (scores > point["mean_balanced_accuracy"])
        )

        dominators = int((uses_no_more & strictly_better).sum())

        counts.append(dominators)
        flags.append(dominators == 0)

    result["on_pareto"] = flags
    result["n_dominators"] = counts

    return result


def pareto_table(table):
    """Run the analysis for every batch and model pair."""
    summary = build_summary(table)

    frames = []

    for _, group in summary.groupby(["batch_id", "model"]):
        frames.append(mark_pareto(group.reset_index(drop=True)))

    result = pd.concat(frames, ignore_index=True)

    result = result.sort_values(
        [
            "batch_id",
            "model",
            "n_sensors",
            "n_labels",
            "mean_balanced_accuracy",
        ],
        ascending=[True, True, True, True, False],
    ).reset_index(drop=True)

    return result


def main():
    root = Path(__file__).resolve().parents[1]
    tables = root / "results" / "tables"

    source = tables / "frontier_performance.csv"

    if not source.exists():
        raise SystemExit(
            "Run python -m src.frontier first."
        )

    table = pd.read_csv(source, dtype={"seed": str})

    result = pareto_table(table)

    result.to_csv(
        tables / "frontier_pareto.csv",
        index=False,
    )

    frontier = result[result["on_pareto"]]

    columns = [
        "batch_id",
        "model",
        "strategy",
        "n_sensors",
        "n_labels",
        "mean_balanced_accuracy",
    ]

    print(f"{len(result)} settings, {len(frontier)} on the frontier")
    print()
    print(
        frontier[columns].round(4).to_string(index=False)
    )
    print(
        "\nSaved results/tables/frontier_pareto.csv"
    )


if __name__ == "__main__":
    main()
