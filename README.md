# AgriPak Low-Yield Risk Prediction

A machine learning project for AgriPak Farms. The is for the  fields which are at risk of low yield before harvest so there is no any diffculty for the farmers.

## Repository structure

```
data/         crop_data.csv (raw), train.csv and test.csv (split outputs)
src/          paths.py, load_clean.py, split.py, baseline.py, leakage_check.py
notebooks/    exploratory notebooks (none yet)
results/      baseline_metrics.json, correlations.csv
requirements.txt
```

## Setup

Python 3.11 . Install the pinned dependencies:

```bash
pip install -r requirements.txt
```

pandas 3.0.6, scikit-learn 1.9.1.

## How to run the pipeline

The code may be run by the orders as:

```bash
python src/split.py       
python src/baseline.py    
python src/leakage_check.py 
```

split.py sets a fixed seed (42), so running it on the same crop_data.csv gives the same train.csv and test.csv every time. I ran it and got the same rows as the committed files.

## Data cleaning decisions

The raw file has 50,000 rows and 10 columns.

| Step | Decision | Reason |
|---|---|---|
| Missing values | Numeric columns filled with the median, categorical columns with the mode.  | The file has zero missing values. The rule is kept so the pipeline still runs if future data has gaps. |
| Duplicates | Exact duplicate rows are dropped. | Found 0 duplicates, so nothing was removed. |
| Data types | `region`, `soil_type`, `crop`, `weather_condition` cast to `category`. Other types kept as read. | These are nominal labels. |
| Category values | Checked by hand. Each column has a small, clean set of labels: 4 regions, 6 soil types, 6 crops, 3 weather conditions. | No typos or case variants found. |
| Target | `low_yield_risk` is 0 or 1. The class balance is 65% no risk, 35% risk. | Accuracy alone is misleading here, so precision, recall and F1 are also reported. |



## Train-test split

The split is stratified on `low_yield_risk` with an 80/20 ratio .

| Split | Rows | Positive rate |
|---|---|---|
| Train | 40,000 | 35.0% |
| Test | 10,000 | 35.0% |

## Baseline results

The model is a scikit-learn pipeline. Categorical features are one-hot encoded and numeric features are standardized. The classifier is Logistic Regression with `max_iter=1000`.

Scores on the held-out test set (10,000 rows):

| Metric | Score |
|---|---|
| Accuracy | 0.9187 |
| Precision | 0.8884 |
| Recall | 0.8780 |
| F1 | 0.8832 |

Confusion matrix on the test set:

| | Predicted 0 | Predicted 1 |
|---|---|---|
| Actual 0 (no risk) | 6,114 | 386 |
| Actual 1 (risk) | 427 | 3,073 |


## Leakage check

The check computes the Pearson correlation between every feature and the target, after one-hot encoding the categorical columns. It uses the training split only, so the test set is not inspected during this step. The threshold is |r| > 0.9. Full results are in `results/correlations.csv`.

**Flagged columns: none.
** No feature exceeds the 0.9 threshold.

The strongest correlations are listed below for context. 

| Feature | Correlation with target | Assessment |
|---|---|---|
| `rainfall_mm` | -0.637 | IT=t is like a predictor so when Higher rainfall goes with lower yield risk. This is the strongest signal, but it is well below the threshold. Confirm with AgriPak that rainfall is recorded before the harvest decision, not after the outcome is known. |
| `fertilizer_used` | -0.336 | It is a management input chosen before the season. |
| `irrigation_used` | -0.265 |  It is a management input chosen before the season. |
| `temperature_c` | -0.067 | Minor signal. |
| `days_to_harvest` | ~0.00 | No linear relationship with the target. |
| All one-hot columns (region, soil, crop, weather) | below ±0.011 | No meaningful linear relationship. |

**Overall assessment.** There was no leakage  found. Nothing is near the threshold, and the top features are all inputs that a farmer would know before harvest, with the rainfall timing as the one point to confirm.
