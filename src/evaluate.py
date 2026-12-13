"""Lab: Model evaluation metrics
Metrics and confusion matrix for ethanol (1) vs ethylene (2), used by all the report scripts.
Run: not run directly, it is imported by the other scripts (python -m src.validation_report etc.)
"""

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

LABELS = [1, 2]
FEATURES = [f"f{i:03d}" for i in range(1, 129)]


# ---------- 1: metrics for the two gases ----------
def calculate_metrics(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    #   checks on the labels
    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("Labels must be one-dimensional.")
    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("Labels must be nonempty and have equal lengths.")
    if not np.isin(y_true, LABELS).all():
        raise ValueError("True labels must be 1 or 2.")
    if not np.isin(y_pred, LABELS).all():
        raise ValueError("Predicted labels must be 1 or 2.")
    if set(y_true) != set(LABELS):
        raise ValueError("This report requires both gases in y_true.")

    recalls = recall_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)

    metrics = {
        "n_samples": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
        "recall_macro": float(recalls.mean()),
        "macro_f1": f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
        "recall_ethanol": recalls[0],
        "recall_ethylene": recalls[1],
    }

    matrix = confusion_matrix(y_true, y_pred, labels=LABELS)

    return metrics, matrix


# ---------- 2: score a fitted model ----------
def evaluate_model(model, dataset, feature_cols):
    #   checks on the inputs
    if not feature_cols or len(feature_cols) != len(set(feature_cols)):
        raise ValueError("Choose a nonempty list of unique features.")
    if not set(feature_cols).issubset(FEATURES):
        raise ValueError("Only f001 through f128 are allowed as inputs.")

    required = set(feature_cols) | {"gas_id"}

    if not required.issubset(dataset.columns):
        raise ValueError("The dataset is missing required columns.")
    if dataset.empty:
        raise ValueError("The evaluation dataset is empty.")
    if not np.isfinite(dataset[feature_cols].to_numpy(dtype=float)).all():
        raise ValueError("Sensor values must be finite numbers.")

    predictions = model.predict(dataset[feature_cols])

    return calculate_metrics(dataset["gas_id"], predictions)