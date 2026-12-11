# Sensor scores, PCA and drift: note for the Discussion

Author: Nurlan. Sent with `sensor_scores.csv`, `pca_explained_variance.csv`,
`pca_by_gas.png`, `pca_by_batch.png`, `sensor_drift_heatmap.png` and
`sensor_importance_vs_stability.png`. The score definitions are in
`selection_method.md` (sent earlier) and are not repeated here.

## 1. `sensor_scores.csv`

One row per sensor (1-16): Figaro model, importance score (mean and standard
deviation) and rank, stability score and rank, hybrid score and rank, the
strategies whose 4-sensor and 8-sensor subsets contain the sensor
(`selected_in_4`, `selected_in_8`) and the random seeds whose random subsets
contain it (`random_seeds_4`, `random_seeds_8`). All scores use source batches
1-5 only. A larger importance score means a more important sensor; a smaller
stability score means a more stable sensor; rank 1 is the best in each case.

**Sensor models.** The dataset creators list the order of the sensors in the
data (channels CH0-CH15) as TGS2602, TGS2602, TGS2600, TGS2600, TGS2610,
TGS2610, TGS2620, TGS2620, followed by the same eight again (Fonollosa,
Rodriguez-Lujan, Huerta, Data in Brief 3, 2015, 85-89,
doi:10.1016/j.dib.2015.01.003). We take CH0 as sensor 1, which assumes that
this order is the sensor order of the 128-feature vector.

| Model | Sensors |
|---|---|
| TGS2600 | 3, 4, 11, 12 |
| TGS2602 | 1, 2, 9, 10 |
| TGS2610 | 5, 6, 13, 14 |
| TGS2620 | 7, 8, 15, 16 |

## 2. Observations (descriptive, source-only rankings)

- The four most important sensors (9, 1, 2, 10) are the four TGS2602 units.
  The importance of all other sensors is close to zero or slightly negative.
- The four TGS2620 units (7, 8, 15, 16) have the importance ranks 15, 16, 11
  and 12, and stability ranks 12, 16, 15 and 14, so all four are among the five
  least stable sensors (the fifth is sensor 13, a TGS2610).
- The most stable sensors are 6 and 5 (TGS2610), 4 (TGS2600) and 10 and 9
  (TGS2602).
- Each model has only four units, and no chemical explanation of these
  patterns was tested.

## 3. Use of future batches

Sensor selection uses batches 1-5 only. The PCA and the drift heatmap also
show batches 6-10, but only to describe the data; they were not used to select
sensors or to change a ranking.

## 4. PCA

`StandardScaler` and PCA are fitted on batches 1-5 and applied to batches
6-10. `pca_explained_variance.csv` holds the explained variance: PC1 40.1%,
PC2 21.9% (62.0% together) and 93.2% for the first ten components.
`pca_by_gas.png` shows source and future batches side by side (blue = ethanol,
red = ethylene). `pca_by_batch.png` has one panel per gas, coloured by batch
ID (1-10). PCA is a descriptive visualisation and does not show that the gases
are indistinguishable.

## 5. Drift

The standardized mean shift of a feature is (batch mean - mean of batches 1-3)
/ standard deviation of batches 1-3, computed per gas; a sensor value is the
mean absolute shift of its eight features (observations of 10-300 ppmv only).
`sensor_drift_heatmap.png` shows it for each sensor and batch (colour capped at
the 95th percentile). The pattern differs between sensors, gases and batches,
and it does not increase steadily with batch number. We make no claim about the
physical cause: concentration differences between gases and batches
(`concentration_summary.md`) and experimental conditions may also contribute.

## 6. Limitations

- Importance is clearly above zero for only four sensors, so ranks 5-16 rest on
  very small differences.
- The stability score uses batches 4-5, which cover few concentration levels
  (see `concentration_summary.md`), so it is noisy.
- At 8 sensors the importance, stability and hybrid rankings select the same
  subset.
