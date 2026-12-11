import pandas as pd, yaml
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import balanced_accuracy_score
from src.split import make_temporal_splits

config = yaml.safe_load(open("config.yaml", encoding="utf-8"))
df = pd.read_csv("data/processed/ethanol_ethylene.csv")
parts = make_temporal_splits(df, config)

FEATURES = [f"f{i:03d}" for i in range(1, 129)]
X_train, y_train = parts["train"][FEATURES], parts["train"]["gas_id"]
X_val, y_val = parts["validation"][FEATURES], parts["validation"]["gas_id"]

for k in [1, 3, 5, 7, 9, 11, 15, 21, 31, 41]:
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    model.fit(X_train, y_train)
    print(k, balanced_accuracy_score(y_train, model.predict(X_train)),
             balanced_accuracy_score(y_val, model.predict(X_val)))