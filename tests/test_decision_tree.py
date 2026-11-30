import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from src.decision_tree import (
    FEATURES,
    make_decision_tree,
    select_depth,
)


def make_demo_parts():
    train = pd.DataFrame(
        0.0, index=range(6), columns=FEATURES
    )

    train["f001"] = [-3, -2, -1, 1, 2, 3]
    train["gas_id"] = [1, 1, 1, 2, 2, 2]
    train["batch_id"] = [1, 2, 3, 1, 2, 3]

    validation = pd.DataFrame(
        0.0, index=range(100, 104), columns=FEATURES
    )

    validation["f001"] = [-2.5, -0.5, 0.5, 2.5]
    validation["gas_id"] = [1, 1, 2, 2]
    validation["batch_id"] = [4, 4, 5, 5]

    return {
        "train": train,
        "validation": validation
    }
    
    
def test_tree_learns_known_rule():
    parts = make_demo_parts()
    train = parts["train"]
    validation = parts["validation"]

    model = make_decision_tree(max_depth=2)

    model.fit(
        train[FEATURES],
        train["gas_id"]
    )

    predictions = model.predict(
        validation[FEATURES]
    )

    assert predictions.tolist() == [1, 1, 2, 2]
    assert model.n_features_in_ == 128


def test_depth_selection_uses_configured_tie_order():
    parts = make_demo_parts()
    depths = [2, 3, 5, 8, None]

    table, best_depth = select_depth(
        parts, FEATURES, depths
    )

    assert len(table) == 5
    assert (table["validation_ba"] == 1.0).all()
    assert best_depth == 2


def test_tree_accepts_four_sensor_subset():
    parts = make_demo_parts()
    selected_features = FEATURES[:32]

    model = make_decision_tree(max_depth=2)

    model.fit(
        parts["train"][selected_features],
        parts["train"]["gas_id"]
    )

    predictions = model.predict(
        parts["validation"][selected_features]
    )

    assert model.n_features_in_ == 32
    assert predictions.tolist() == [1, 1, 2, 2]
    
    
def test_selection_preserves_input_data():
    parts = make_demo_parts()

    train_before = parts["train"].copy(deep=True)
    validation_before = parts["validation"].copy(deep=True)

    select_depth(parts, FEATURES, [2, 3])

    pd.testing.assert_frame_equal(
        parts["train"], train_before
    )

    pd.testing.assert_frame_equal(
        parts["validation"], validation_before
    )


def test_selection_fits_only_training_rows(monkeypatch):
    parts = make_demo_parts()
    original_fit = DecisionTreeClassifier.fit
    fitted_rows = []

    def checked_fit(self, X, y, *args, **kwargs):
        pd.testing.assert_frame_equal(
            X, parts["train"][FEATURES]
        )

        pd.testing.assert_series_equal(
            y, parts["train"]["gas_id"]
        )

        fitted_rows.append(len(X))

        return original_fit(
            self, X, y, *args, **kwargs
        )

    monkeypatch.setattr(
        DecisionTreeClassifier,
        "fit",
        checked_fit
    )

    select_depth(
        parts, FEATURES, [2, 3, 5, 8, None]
    )

    assert fitted_rows == [6, 6, 6, 6, 6]