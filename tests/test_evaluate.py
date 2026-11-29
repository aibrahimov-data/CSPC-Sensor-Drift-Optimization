import numpy as np
import pandas as pd
import pytest

from sklearn.dummy import DummyClassifier

from src.evaluate import calculate_metrics, evaluate_model


def test_metrics_match_hand_calculation():
    metrics, matrix = calculate_metrics(
        [1, 1, 1, 1, 2, 2],
        [1, 1, 1, 2, 2, 1]
    )

    assert metrics["n_samples"] == 6
    assert metrics["accuracy"] == pytest.approx(4 / 6)
    assert metrics["balanced_accuracy"] == pytest.approx(0.625)
    assert metrics["macro_f1"] == pytest.approx(0.625)
    assert metrics["precision_macro"] == pytest.approx(0.625)
    assert metrics["recall_ethanol"] == pytest.approx(0.75)
    assert metrics["recall_ethylene"] == pytest.approx(0.50)

    np.testing.assert_array_equal(
        matrix, [[3, 1], [1, 1]]
    )


def test_one_predicted_class_is_allowed():
    metrics, matrix = calculate_metrics(
        [1, 1, 2, 2],
        [1, 1, 1, 1]
    )

    assert metrics["balanced_accuracy"] == pytest.approx(0.5)
    assert metrics["macro_f1"] == pytest.approx(1 / 3)

    np.testing.assert_array_equal(
        matrix, [[2, 0], [2, 0]]
    )


@pytest.mark.parametrize("truth,prediction", [
    ([], []),
    ([1, 2], [1]),
    ([[1, 2]], [[1, 2]]),
    ([1, 2], [1, 3]),
    ([1, 3], [1, 2]),
    ([1, 1], [1, 2]),
])
def test_invalid_labels_are_rejected(truth, prediction):
    with pytest.raises(ValueError):
        calculate_metrics(truth, prediction)


def test_evaluate_model_uses_sensor_columns_only():
    df = pd.DataFrame({
        "f001": [0.0, 1.0, 2.0, 3.0],
        "gas_id": [1, 1, 2, 2],
        "batch_id": [4, 4, 5, 5],
    })

    model = DummyClassifier(strategy="most_frequent")
    model.fit(df[["f001"]], df["gas_id"])

    metrics, matrix = evaluate_model(
        model, df, ["f001"]
    )

    assert metrics["balanced_accuracy"] == pytest.approx(0.5)
    assert matrix.sum() == len(df)

    with pytest.raises(ValueError):
        evaluate_model(
            model, df, ["f001", "gas_id"]
        )