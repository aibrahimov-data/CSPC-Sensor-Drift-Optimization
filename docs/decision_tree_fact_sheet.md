# Decision Tree fact sheet

## Purpose and inputs

Classify ethanol (1) and ethylene (2) using sensor features.

The full-array model uses f001 through f128, representing 16 sensors.

Sample ID, batch ID, gas label and concentration are excluded from predictors.

## Training and selection

- Classifier: scikit-learn DecisionTreeClassifier.
- Splitting criterion: entropy.
- Random seed: 42.
- Candidate depths, in order: 2, 3, 5, 8, None.
- Candidate training: batches 1-3, containing 1,541 observations.
- Validation: batches 4-5, containing 175 observations.
- Selection: highest validation Balanced Accuracy; keep the first candidate on ties.
- Selected depth: 2. All five candidates tied on validation Balanced Accuracy.
- Final source model: refitted on batches 1-5, containing 1,716 observations.

## Source-validation results

These scores come from training on batches 1-3 and evaluating on batches 4-5:

- Accuracy: 0.971429.
- Balanced Accuracy: 0.972826.
- Macro F1: 0.971414.
- Ethanol recall: 0.945652.
- Ethylene recall: 1.000000.
- Confusion matrix: [[87, 5], [0, 83]].

Matrix rows are actual classes and columns are predicted classes,
ordered ethanol then ethylene.

## Interpretation and limits

Deeper candidates improved training performance but did not improve
validation Balanced Accuracy in this experiment.

The smaller depth was selected using the stated tie rule.

Validation observations were used for parameter selection, so these
are not independent future-test results.

The tree image represents the model refitted on batches 1-5.
The scores above refer to the earlier validation experiment.

## Reproduction

- Tree selection and image: python -m src.decision_tree
- Shared validation report: python -m src.validation_report
- Tree tests: python -m pytest tests/test_decision_tree.py -v

Synthetic test data check software behavior and are not real sensor measurements.