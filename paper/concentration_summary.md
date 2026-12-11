# Concentration summary and sensitivity check

Author: Nurlan. Sent with `concentration_summary.csv`. Reproducible with
`python -m src.concentration_summary` and `python -m src.concentration`
(outputs in `results/tables/`: `concentration_summary.csv`,
`concentration_sensitivity.csv`). Class IDs 1 and 2 are called ethanol and
ethylene as in `frozen_protocol.md`; the independent label audit is handled
separately (İsmayıl, Kərim).

## 1. The summary table

`concentration_summary.csv` has one row per gas and batch. A "level" is the
concentration rounded to 0.1 ppmv. Columns: number of measurements, min,
median and max ppmv, number of levels, most common level and its share,
observations inside 10-300 ppmv, above 300 ppmv, outside the range stated in
the team plan for that gas (ethanol 10-600, ethylene 10-300), missing or
non-positive values, number of levels shared with batches 1-3 of the same gas,
and the share of observations at those shared levels (1.0 for batches 1-3 by
construction).

| Batch | Ethanol n | Ethanol ppmv (levels) | Ethylene n | Ethylene ppmv (levels) |
|---:|---:|---|---:|---|
| 1 | 90 | 10-275 (14) | 98 | 10-275 (14) |
| 2 | 164 | 10-600 (16) | 334 | 10-300 (15) |
| 3 | 365 | 10-250 (11) | 490 | 25-250 (10) |
| 4 | 64 | 50-250 (5) | 43 | 100 (1) |
| 5 | 28 | 100-250 (2) | 40 | 50-225 (2) |
| 6 | 514 | 10-250 (10) | 574 | 10-250 (10) |
| 7 | 649 | 2.5-250 (28) | 662 | 2.5-300 (33) |
| 8 | 30 | 10 (1) | 30 | 10 (1) |
| 9 | 61 | 10 (1) | 55 | 10 (1) |
| 10 | 600 | 2.5-250 (7) | 600 | 10-250 (6) |

The counts add up to 2,565 ethanol and 2,926 ethylene observations. No
missing or non-positive concentration values were found.

## 2. Findings

- **Narrow coverage in some batches.** Batches 8 and 9 contain a single level
  (10 ppmv) for both gases, batch 4 ethylene only 100 ppmv, and batches 4-5
  (the validation batches) have 1-5 levels per gas. In batch 5 the two gases
  have no level in common (ethanol: 12 observations at 100 ppmv and 16 at
  250 ppmv; ethylene: 20 at 50 ppmv and 20 at 225 ppmv), so concentration and
  gas are fully confounded there. In batch 4 the only ethylene level
  (100 ppmv, 43 observations) is shared with 18 of the 64 ethanol
  observations; the other ethanol observations are at 250 (31), 50, 150 and
  200 ppmv.
- **Batch 7 is the most irregular.** It has 28 (ethanol) and 33 (ethylene)
  distinct levels against at most 16 in any other batch. Only 10 and 11 of
  these levels also occur in batches 1-3, which covers 40.5% (ethanol) and
  42.3% (ethylene) of its observations; the rest lie at levels not seen in
  batches 1-3 for that gas.
- **Suspicious or unusual values.** 2.5 ppmv, below the stated lower bound of
  10 ppmv, occurs in batch 7 (2 ethanol, 2 ethylene) and batch 10 (40
  ethanol). 16 ethanol observations in batch 2 are above 300 ppmv (maximum
  600). These values were not removed from the data; the 10-300 ppmv filter
  excludes them (60 of 5,491 observations).
- **Temporal comparison at the same gas and concentration.** For batches 4,
  5, 6, 8, 9 and 10, at least 93% of the observations lie at levels that also
  occur in batches 1-3 for the same gas, so such a comparison is possible in
  principle. It is limited by the very few levels in batches 4, 5, 8 and 9,
  and it covers only 41-42% of batch 7. A comparison restricted to single
  shared levels has not been run.

## 3. Sensitivity experiment (done)

The final source models were fitted on batches 1-5 and evaluated separately
on each future batch. Two models: the main KNN (k = 21, all 16 sensors) and a
diagnostic Decision Tree (entropy, maximum depth 3) that sees concentration
only. It checks for dataset confounding and is not a gas sensor model. Three
conditions:

- **all:** all observations.
- **common_range:** fitting and test data restricted to 10-300 ppmv.
- **matched:** fitting data restricted to 10-300 ppmv; within each batch the
  test data are subsampled to equal numbers of ethanol and ethylene in each of
  four bins (10-50, 50-100, 100-200, 200-300 ppmv), seed 42.

Nothing was tuned or selected using these results.

Balanced Accuracy of the KNN with sensor features:

| Batch | n ethanol / ethylene (all) | all | common range | matched | n ethanol / ethylene (matched) |
|---:|---|---:|---:|---:|---|
| 6 | 514 / 574 | 0.961 | 0.963 | 0.963 | 510 / 510 |
| 7 | 649 / 662 | 0.937 | 0.945 | 0.954 | 603 / 603 |
| 8 | 30 / 30 | 0.983 | 0.983 | 0.983 | 30 / 30 |
| 9 | 61 / 55 | 1.000 | 1.000 | 1.000 | 55 / 55 |
| 10 | 600 / 600 | 0.857 | 0.926 | 0.928 | 560 / 560 |

- The concentration-only tree reached a Balanced Accuracy of 0.500-0.507 in
  every batch and condition (Macro F1 0.32-0.45), which means it predicted
  almost only one class. In these tests concentration alone did not predict the
  gas.
- The sensor-based Balanced Accuracy did not decrease when concentration
  differences were controlled. The changes are at most 0.003 for batches 6, 8
  and 9, +0.008 (common range) and +0.017 (matched) for batch 7, and +0.069
  and +0.071 for batch 10. In batch 10 the restriction removes both fitting
  observations above 300 ppmv (batch 2) and the 40 test observations at 2.5
  ppmv, and this table cannot separate the two effects.

## 4. Not done and limitations

- Not done: matching by exact concentration level, a comparison at single
  shared levels, the concentration-only check on the validation batches, the
  sensitivity of the Decision Tree, of the 4- and 8-sensor subsets and of the
  recalibration results.
- The matching uses four coarse bins and one random seed. Batches 8 and 9 are
  small and contain a single level (10 ppmv), so their results are noisy.
- The concentration-only model is one shallow tree. A Balanced Accuracy of
  about 0.5 does not prove that concentration carries no information about the
  gas.
- Concentration differences between gases and batches remain partly
  confounded. Because the validation batches cover few levels, the sensor
  based validation results cannot exclude an influence of concentration.
- These results do not show physical sensor ageing.
