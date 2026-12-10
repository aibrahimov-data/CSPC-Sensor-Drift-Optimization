"""Full pipeline: raw data -> processed -> selection -> models -> baseline
-> subsets -> recalibration -> frontier -> Pareto -> figures.

Run all steps:      snakemake --cores 1
Preview the plan:   snakemake -n --cores 1
Draw the graph:     snakemake --dag | dot -Tpng > dag.png
"""

import sys
from pathlib import Path

# Use the Python that runs Snakemake, so the active conda env is kept.
PYTHON = f'"{sys.executable}"'
CONFIG = "config.yaml"

PROCESSED = "data/processed"
TABLES = "results/tables"
FIGURES = "results/figures"

DATA = [
    f"{PROCESSED}/all_measurements.csv",
    f"{PROCESSED}/ethanol_ethylene.csv",
    f"{PROCESSED}/data_audit.csv",
]

SUBSET_TABLE = f"{TABLES}/subset_performance.csv"
HAS_SUBSET = Path("src/subset_report.py").exists()

MODEL_TABLES = [
    f"{TABLES}/knn_validation.csv",
    f"{TABLES}/decision_tree_validation.csv",
    f"{TABLES}/validation_model_comparison.csv",
    f"{TABLES}/knn_validation_confusion.csv",
    f"{TABLES}/decision_tree_validation_confusion.csv",
    f"{TABLES}/dummy_validation_confusion.csv",
    f"{TABLES}/knn_validation_recall.csv",
    f"{TABLES}/pca_explained_variance.csv",
]

SENSOR_TABLES = [
    f"{TABLES}/sensor_drift_by_batch.csv",
    f"{TABLES}/sensor_stability.csv",
    f"{TABLES}/sensor_rankings.csv",
    f"{TABLES}/selected_sensors.csv",
    f"{TABLES}/sensor_scores.csv",
    f"{TABLES}/concentration_distribution.csv",
    f"{TABLES}/concentration_sensitivity.csv",
    f"{TABLES}/concentration_summary.csv",
]

BASELINE = [
    f"{TABLES}/future_split_membership.csv",
    f"{TABLES}/future_batch_performance.csv",
]

STUDY = [
    f"{TABLES}/recalibration_performance.csv",
    f"{TABLES}/frontier_performance.csv",
    f"{TABLES}/frontier_pareto.csv",
]

FIGURES_LIST = [
    f"{FIGURES}/decision_tree.png",
    f"{FIGURES}/knn_k_curve.png",
    f"{FIGURES}/pca_by_gas.png",
    f"{FIGURES}/pca_by_batch.png",
    f"{FIGURES}/sensor_drift_heatmap.png",
    f"{FIGURES}/sensor_importance_vs_stability.png",
    f"{FIGURES}/concentration_sensitivity.png",
    f"{FIGURES}/future_batch_accuracy.png",
    f"{FIGURES}/frontier_performance.png",
]

rule all:
    input:
        DATA,
        MODEL_TABLES,
        SENSOR_TABLES,
        BASELINE,
        STUDY,
        FIGURES_LIST,
        ([SUBSET_TABLE] if HAS_SUBSET else []),


rule parse:
    """Raw UCI text files -> processed tables."""
    input:
        "data/raw",
        "src/parse.py",
        CONFIG,
    output:
        DATA,
    shell:
        f"{PYTHON} -m src.parse"


rule knn_validation:
    """KNN k selection on the source batches."""
    input:
        f"{PROCESSED}/ethanol_ethylene.csv",
        CONFIG,
        "src/knn.py",
    output:
        f"{TABLES}/knn_validation.csv",
    shell:
        f"{PYTHON} -m src.knn"


rule knn_report:
    """KNN recall table and k curve."""
    input:
        f"{TABLES}/knn_validation.csv",
        f"{PROCESSED}/ethanol_ethylene.csv",
        CONFIG,
        "src/knn_report.py",
    output:
        f"{TABLES}/knn_validation_recall.csv",
        f"{FIGURES}/knn_k_curve.png",
    shell:
        f"{PYTHON} -m src.knn_report"


rule decision_tree_validation:
    """Tree depth selection and tree figure."""
    input:
        f"{PROCESSED}/ethanol_ethylene.csv",
        CONFIG,
        "src/decision_tree.py",
    output:
        f"{TABLES}/decision_tree_validation.csv",
        f"{FIGURES}/decision_tree.png",
    shell:
        f"{PYTHON} -m src.decision_tree"


rule validation_report:
    """KNN, Tree and Dummy on the validation batches."""
    input:
        f"{PROCESSED}/ethanol_ethylene.csv",
        f"{TABLES}/knn_validation.csv",
        f"{TABLES}/decision_tree_validation.csv",
        CONFIG,
        "src/validation_report.py",
    output:
        f"{TABLES}/validation_model_comparison.csv",
        f"{TABLES}/knn_validation_confusion.csv",
        f"{TABLES}/decision_tree_validation_confusion.csv",
        f"{TABLES}/dummy_validation_confusion.csv",
    shell:
        f"{PYTHON} -m src.validation_report"


rule pca:
    """PCA explained variance and two PCA figures."""
    input:
        f"{PROCESSED}/ethanol_ethylene.csv",
        CONFIG,
        "src/pca_analysis.py",
        "src/split.py",
    output:
        f"{TABLES}/pca_explained_variance.csv",
        f"{FIGURES}/pca_by_gas.png",
        f"{FIGURES}/pca_by_batch.png",
    shell:
        f"{PYTHON} -m src.pca_analysis"


rule sensor_drift:
    """Sensor drift per batch, stability table and heatmap."""
    input:
        f"{PROCESSED}/ethanol_ethylene.csv",
        CONFIG,
        "src/drift.py",
    output:
        f"{TABLES}/sensor_drift_by_batch.csv",
        f"{TABLES}/sensor_stability.csv",
        f"{FIGURES}/sensor_drift_heatmap.png",
    shell:
        f"{PYTHON} -m src.drift"


rule selection:
    """Importance, stability and hybrid sensor ranking."""
    input:
        f"{PROCESSED}/ethanol_ethylene.csv",
        CONFIG,
        "src/selection.py",
        "src/split.py",
    output:
        f"{TABLES}/sensor_rankings.csv",
        f"{TABLES}/selected_sensors.csv",
        f"{FIGURES}/sensor_importance_vs_stability.png",
    shell:
        f"{PYTHON} -m src.selection"


rule sensor_scores:
    """Sensor score table with the Figaro model mapping."""
    input:
        f"{TABLES}/sensor_rankings.csv",
        f"{TABLES}/selected_sensors.csv",
        "src/sensor_scores.py",
    output:
        f"{TABLES}/sensor_scores.csv",
    shell:
        f"{PYTHON} -m src.sensor_scores"


rule concentration:
    """Concentration sensitivity diagnostic."""
    input:
        f"{PROCESSED}/ethanol_ethylene.csv",
        CONFIG,
        "src/concentration.py",
    output:
        f"{TABLES}/concentration_distribution.csv",
        f"{TABLES}/concentration_sensitivity.csv",
        f"{FIGURES}/concentration_sensitivity.png",
    shell:
        f"{PYTHON} -m src.concentration"


rule concentration_summary:
    """Per gas and batch concentration summary."""
    input:
        f"{PROCESSED}/ethanol_ethylene.csv",
        CONFIG,
        "src/concentration_summary.py",
    output:
        f"{TABLES}/concentration_summary.csv",
    shell:
        f"{PYTHON} -m src.concentration_summary"


rule future_baseline:
    """Fixed split membership and 16-sensor future scores."""
    input:
        f"{PROCESSED}/ethanol_ethylene.csv",
        CONFIG,
        "src/future_report.py",
        "src/split.py",
        "src/evaluate.py",
    output:
        f"{TABLES}/future_split_membership.csv",
        f"{TABLES}/future_batch_performance.csv",
        f"{FIGURES}/future_batch_accuracy.png",
    shell:
        f"{PYTHON} -m src.future_report"


if HAS_SUBSET:
    rule subset_baseline:
        """Zero-calibration scores for every sensor subset."""
        input:
            f"{PROCESSED}/ethanol_ethylene.csv",
            f"{TABLES}/selected_sensors.csv",
            f"{TABLES}/future_split_membership.csv",
            CONFIG,
            "src/subset_report.py",
        output:
            SUBSET_TABLE,
        shell:
            f"{PYTHON} -m src.subset_report"


rule recalibration:
    """Full array with 0, 5, 10 and 20 new labels per class."""
    input:
        f"{PROCESSED}/ethanol_ethylene.csv",
        f"{TABLES}/future_split_membership.csv",
        CONFIG,
        "src/recalibration.py",
        "src/future_report.py",
        "src/evaluate.py",
    output:
        f"{TABLES}/recalibration_performance.csv",
    shell:
        f"{PYTHON} -m src.recalibration"


rule frontier:
    """Every sensor subset at every calibration budget."""
    input:
        f"{PROCESSED}/ethanol_ethylene.csv",
        f"{TABLES}/selected_sensors.csv",
        f"{TABLES}/future_split_membership.csv",
        CONFIG,
        "src/frontier.py",
        "src/recalibration.py",
        "src/sensors.py",
    output:
        f"{TABLES}/frontier_performance.csv",
    shell:
        f"{PYTHON} -m src.frontier"


rule pareto:
    """Pareto frontier over sensors, labels and score."""
    input:
        f"{TABLES}/frontier_performance.csv",
        "src/pareto.py",
    output:
        f"{TABLES}/frontier_pareto.csv",
    shell:
        f"{PYTHON} -m src.pareto"


rule frontier_figure:
    """Frontier figure: score against new labels."""
    input:
        f"{TABLES}/frontier_pareto.csv",
        "src/frontier_figure.py",
    output:
        f"{FIGURES}/frontier_performance.png",
    shell:
        f"{PYTHON} -m src.frontier_figure"
