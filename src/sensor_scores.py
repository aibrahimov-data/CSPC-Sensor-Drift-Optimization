"""
Lab: Sensor score table
Combine the sensor rankings and the selected subsets and add the Figaro sensor model for each sensor.
Run: python sensor_scores.py
"""

from pathlib import Path
import pandas as pd


# ---------- setup ----------
project_root = Path(__file__).resolve().parents[1]
tables_dir = project_root / "results" / "tables"

rankings = pd.read_csv(tables_dir / "sensor_rankings.csv")
selected = pd.read_csv(tables_dir / "selected_sensors.csv")

# order of the sensors from the dataset paper, CH0 = sensor 1
sensorModels = {1: "TGS2602", 2: "TGS2602", 3: "TGS2600", 4: "TGS2600",
                5: "TGS2610", 6: "TGS2610", 7: "TGS2620", 8: "TGS2620",
                9: "TGS2602", 10: "TGS2602", 11: "TGS2600", 12: "TGS2600",
                13: "TGS2610", 14: "TGS2610", 15: "TGS2620", 16: "TGS2620"}

scoreColumns = ["importance_score", "importance_std", "importance_rank",
                "stability_score", "stability_rank",
                "hybrid_score", "hybrid_rank"]

dataDriven = ["importance", "stability", "hybrid"]


# ---------- 1: one row per sensor ----------
rows = []

for record in rankings.sort_values("sensor_id").to_dict("records"):
    sensor = int(record["sensor_id"])

    row = {"sensor_id": sensor, "figaro_model": sensorModels[sensor]}
    row.update({column: record[column] for column in scoreColumns})

    #   (1) budget 4:
    atBudget = selected[selected["budget"] == 4]
    dataDrivenRows = atBudget[atBudget["strategy"].isin(dataDriven)]
    randomRows = atBudget[atBudget["strategy"] == "random"]

    row["selected_in_4"] = ";".join(r.strategy for r in dataDrivenRows.itertuples()
                                    if sensor in {int(part) for part in str(r.sensor_ids).split(";")})
    row["random_seeds_4"] = ";".join(str(int(r.seed)) for r in randomRows.itertuples()
                                     if sensor in {int(part) for part in str(r.sensor_ids).split(";")})

    #   (2) budget 8:
    atBudget = selected[selected["budget"] == 8]
    dataDrivenRows = atBudget[atBudget["strategy"].isin(dataDriven)]
    randomRows = atBudget[atBudget["strategy"] == "random"]

    row["selected_in_8"] = ";".join(r.strategy for r in dataDrivenRows.itertuples()
                                    if sensor in {int(part) for part in str(r.sensor_ids).split(";")})
    row["random_seeds_8"] = ";".join(str(int(r.seed)) for r in randomRows.itertuples()
                                     if sensor in {int(part) for part in str(r.sensor_ids).split(";")})

    rows.append(row)

scores = pd.DataFrame(rows)


# ---------- 2: save and print ----------
scores.to_csv(tables_dir / "sensor_scores.csv", index=False)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", None)
print(scores.round(4).to_string(index=False))