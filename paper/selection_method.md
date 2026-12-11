# Sensor selection, KNN and PCA: methods as implemented

Author: Nurlan. Code: `src/sensors.py`, `src/knn.py`, `src/drift.py`,
`src/selection.py`, `src/pca_analysis.py`. Protocol status: Protocol status: the selection and KNN rules below were agreed with Ali and written into `frozen_protocol.md` (Sections 4.2, 4.4 and 5) before any evaluation of future batches. The code was reviewed by Ali in the pull request.; if the review changes a definition, the change will be reported.

All sensor rankings use the source batches only (training batches 1-3,
validation batches 4-5). Batches 6-10 are not used for any selection,
ranking or tuning step.

## 1. Sensor-to-feature mapping (16 sensors x 8 features)

Sensor s (1-16) uses the eight consecutive features f(8(s-1)+1) ... f(8s):
sensor 1 = f001-f008, sensor 2 = f009-f016, ..., sensor 16 = f121-f128.
A budget of 4 sensors is 32 features and 8 sensors is 64 features; every
selected sensor keeps all eight of its features.

## 2. Selection strategies

| Strategy | Criterion | Score direction | Data used |
|---|---|---|---|
| all | all 16 sensors (budget 16 only) | - | - |
| random | `numpy.random.default_rng(seed).choice` of k unique sensors | - | none |
| importance | permutation importance (below) | larger = more important; rank 1 = largest | batches 1-3 (fit), 4-5 (score) |
| stability | standardized mean shift (below) | smaller = more stable; rank 1 = smallest | batches 1-3 (reference), 4-5 (compared) |
| hybrid | 0.5 x importance rank + 0.5 x stability rank | smaller = better; rank 1 = smallest | same as above |

**Importance.** KNN (k = 21, all 16 sensors, `StandardScaler` fitted on
batches 1-3) is fitted on batches 1-3. On the validation batches (4-5), the
eight features of one sensor are shuffled together across observations, and
the increase of the Brier score (probability of ethylene, `predict_proba`) is
recorded. This is repeated 20 times (random generator seed 42) and averaged.
The Brier score is used because the validation balanced accuracy is already
1.0 and cannot separate the sensors. The ranking is computed once and is used
for both classifiers.

**Stability.** For each gas and each feature, the standardized mean shift is
(mean of pooled batches 4-5 - mean of batches 1-3) / standard deviation of
batches 1-3 (sample standard deviation). A sensor's shift is the mean of the
absolute shifts of its eight features, and the sensor score is the average
over the two gases. Only observations with 10-300 ppmv are used. Lower values
mean a more stable sensor.

**Hybrid.** Simple rank sum with equal weights (50% importance rank, 50%
stability rank). Ties are resolved in favour of the more important sensor,
then the smaller sensor ID. The weights were fixed in advance and not tuned.

**Random.** One subset per sampling seed (11, 22, 33, 44, 55) and budget. The
subset of a seed is meant to be used together with the calibration sampling
seed of the same value.

**Budgets.** 4 and 8 sensors for random, importance, stability and hybrid.
Budget 16 is the full array ("all"), because every other strategy would select
all sensors there.

## 3. Selected sensor subsets

| Strategy | 4 sensors | 8 sensors |
|---|---|---|
| importance | 1, 2, 9, 10 | 1, 2, 3, 4, 5, 6, 9, 10 |
| stability | 4, 5, 6, 10 | 1, 2, 3, 4, 5, 6, 9, 10 |
| hybrid | 5, 6, 9, 10 | 1, 2, 3, 4, 5, 6, 9, 10 |

| Random seed | 4 sensors | 8 sensors |
|---:|---|---|
| 11 | 2, 8, 12, 14 | 1, 2, 6, 8, 9, 10, 11, 14 |
| 22 | 4, 6, 10, 11 | 2, 3, 4, 7, 8, 11, 13, 15 |
| 33 | 6, 7, 10, 12 | 5, 7, 8, 11, 13, 14, 15, 16 |
| 44 | 2, 5, 9, 13 | 2, 4, 6, 7, 9, 10, 15, 16 |
| 55 | 11, 12, 13, 14 | 3, 4, 9, 10, 11, 12, 15, 16 |

At 8 sensors the importance, stability and hybrid rankings select the same
subset, so these three strategies differ only at 4 sensors.

## 4. KNN

- scikit-learn `KNeighborsClassifier(n_neighbors=k)` with default settings:
  uniform weights and Euclidean distance (Minkowski, p = 2).
- Input: the 128 sensor features (or the selected sensor features).
  Concentration is not an input feature.
- Scaling: `StandardScaler` fitted on the training data only and then applied
  to validation and future data.
- Tuning: k in {1, 3, 5, 7, 9, 11, 15, 21, 31, 41} (listed in `config.yaml`).
  Each value is fitted on batches 1-3 and scored on batches 4-5; the value
  with the highest validation Balanced Accuracy is selected, ties are resolved
  towards the smallest k.
- Result: k = 21 (validation Balanced Accuracy and Macro F1 are 1.000 for
  k = 21, 31 and 41; train Balanced Accuracy at k = 21 is 0.991). Validation
  confusion matrix: no errors (92 ethanol, 83 ethylene).
- k is selected once with all 16 sensors and is used for every sensor subset.
  The final models are refitted on batches 1-5 (plus calibration samples in
  the recalibration experiment) with this k.
- Metrics: Balanced Accuracy and Macro F1.

## 5. PCA

PCA is used only as a visualisation. It is not a model input and is not used
for sensor selection. `StandardScaler` and PCA (10 components) are fitted on
source batches 1-5 and then applied to batches 6-10. The first two components
explain 40.1% and 21.9% of the variance (62.0% together).

## 6. Limitations

- Importance is clearly above zero only for sensors 9, 1, 2 and 10; for the
  other sensors it is close to zero or slightly negative, so ranks 5-16 rest
  on very small differences.
- The stability score uses only batches 4-5 and a 10-300 ppmv filter that
  removes only 60 of 5,491 observations; it does not equalise concentration
  distributions.
- The rankings describe the source period and do not show how the selected
  sensors perform on future batches.
