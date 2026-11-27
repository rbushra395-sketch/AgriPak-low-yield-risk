"""Correlate every feature with the target and flag suspicious columns.

Uses the TRAINING split only, so the test set is not inspected during
feature screening.
"""
import pandas as pd

from paths import RESULTS_DIR, TARGET, TRAIN_FILE

THRESHOLD = 0.9

train = pd.read_csv(TRAIN_FILE)
encoded = pd.get_dummies(train, dtype=int)

corr = encoded.corr()[TARGET].drop(TARGET)
corr = corr.reindex(corr.abs().sort_values(ascending=False).index)

print("\nCorrelation of each feature with the target (train split):")
print(corr)

flagged = corr[corr.abs() > THRESHOLD]
print(f"\nFlagged (|correlation| > {THRESHOLD}):",
      "NONE" if flagged.empty else list(flagged.index))

RESULTS_DIR.mkdir(exist_ok=True)
corr.to_csv(RESULTS_DIR / "correlations.csv", header=["correlation_with_target"])
