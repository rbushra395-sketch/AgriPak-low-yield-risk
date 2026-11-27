"""Logistic Regression baseline, evaluated on the held-out test set."""
import json

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from paths import RESULTS_DIR, TARGET, TRAIN_FILE, TEST_FILE

train = pd.read_csv(TRAIN_FILE)
test = pd.read_csv(TEST_FILE)

X_train, y_train = train.drop(columns=TARGET), train[TARGET]
X_test, y_test = test.drop(columns=TARGET), test[TARGET]

cat = ["region", "soil_type", "crop", "weather_condition"]
num = ["rainfall_mm", "temperature_c", "days_to_harvest",
       "fertilizer_used", "irrigation_used"]

prep = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ("num", StandardScaler(), num),
])
model = Pipeline([
    ("prep", prep),
    ("clf", LogisticRegression(max_iter=1000, random_state=42)),
])
model.fit(X_train, y_train)
pred = model.predict(X_test)

scores = {
    "accuracy": accuracy_score(y_test, pred),
    "precision": precision_score(y_test, pred),
    "recall": recall_score(y_test, pred),
    "f1": f1_score(y_test, pred),
}
print(scores)
RESULTS_DIR.mkdir(exist_ok=True)
with open(RESULTS_DIR / "baseline_metrics.json", "w") as f:
    json.dump(scores, f, indent=2)
