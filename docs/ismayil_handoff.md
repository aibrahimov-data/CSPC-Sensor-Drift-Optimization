# Ismayil: model and evaluation handoff

## Ready modules

- src/decision_tree.py: tree creation, depth selection and visualization.
- src/evaluate.py: shared metrics and confusion matrices.
- src/validation_report.py: source-validation comparison.
- src/future_report.py: future baseline, model fitting and test-set preparation.

Tests cover parsing, tree behavior, evaluation, future splits and
compatibility with the saved sensor selections.

## Selected settings

- Decision Tree: entropy, max_depth=2, random_state=42.
- KNN: selected_k=21, with StandardScaler fitted on training data only.
- Parameters were selected on batches 4-5 after fitting on batches 1-3.
- Future evaluation fits models on batches 1-5.
- Future-test scores must not be used to select new parameters.

## Using a sensor subset

Read a row from results/tables/selected_sensors.csv.

Split its features field on semicolons and preserve the order.

Example calls:

    features = selected_row["features"].split(";")
    models = fit_models(train_df, config, features)
    scores, matrix = evaluate_model(
        models["decision_tree"], test_df, features
    )

Import fit_models from src.future_report.
Import evaluate_model from src.evaluate.

train_df and test_df must contain the observations allowed by the experiment.
Use the same ordered features for fitting and prediction.

For recalibration, train_df may combine source observations and permitted
calibration observations. Locked test observations must remain excluded.

## Locked observations

results/tables/future_split_membership.csv records each future sample's role.

- Batches 6, 8, 9: full_batch evaluation.
- Batches 7, 10: calibration_pool and locked_test groups.
- Holdout seed: 2026.
- Locked rows stay the same across classifiers, sensor budgets and calibration budgets.
- Match membership records to the dataset using sample_id.
- Zero-calibration and recalibrated models must use the same locked test rows.

## Commands

- All tests: python -m pytest -q
- Tree selection and image: python -m src.decision_tree
- Validation comparison: python -m src.validation_report
- Future baseline: python -m src.future_report

## Remaining team integration

- Run and review the sensor-subset and recalibration experiments.
- Connect the modules and output files to the team's Snakefile.
- Check reproduction in the documented team environment.
- Review results and contribution statements for the final report.

The integration tests check compatibility using source training and
validation data. They do not establish the final performance of
recalibrated models.