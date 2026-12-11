# Telco Customer Churn Prediction Pipeline

Train and evaluate a logistic regression model, then rank customers from an
unlabeled CSV for a retention campaign.

## Setup and data

Use Python 3.12. Download version 2 of the synthetic
[Telecom Subscription Customer Churn Dataset](https://www.kaggle.com/datasets/beamhonor0911/telecom-subscription-customer-churn-dataset)
and put `telecom_churn.csv` in `data/`. The run below used CSV SHA-256
`8690de19fe24a18b6b5847c66a0d4042bbe234a46506c984bf86d01200b6aee5`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Train, compare, and batch predict

```bash
python main.py train --input data/telecom_churn.csv --output-dir artifacts/telco-v2
python main.py compare --input data/telecom_churn.csv --output-dir artifacts/telco-compare
python main.py predict --input data/customers.csv --model artifacts/telco-v2/model.joblib --output artifacts/predictions.csv --report artifacts/scoring_report.json
```

Optional training and evaluation modes:

```bash
# Platt-calibrated probabilities (preserves ranking while calibrating churn probabilities)
python main.py train --input data/telecom_churn.csv --output-dir artifacts/telco-calibrated --model-type calibrated_logistic

# Non-linear tree baseline with native missing-value splits
python main.py train --input data/telecom_churn.csv --output-dir artifacts/telco-gbdt --model-type hist_gbdt

# Chronological holdout + expanding-window TimeSeriesSplit CV
python main.py train --input data/telecom_churn.csv --output-dir artifacts/telco-temporal --split-strategy temporal --time-column signup_date

# Campaign ROI / expected-value threshold optimization (OOF-selected, evaluated on holdout)
python main.py train --input data/telecom_churn.csv --output-dir artifacts/telco-roi --model-type calibrated_logistic --contact-cost 10 --retention-value 150
```

Training writes a fitted preprocessing and model pipeline to `model.joblib`
and an evaluation report to `metrics.json`. The report records the input
checksum, per-feature missing rates, package versions, split settings,
per-fold CV scores (AP, ROC-AUC, Brier score, log-loss, and ECE),
leakage-free out-of-fold F1 (and optional campaign-profit) threshold
selection, solver convergence diagnostics, linear feature drivers, a
PII-free `training_reference` histogram profile for PSI drift monitoring,
majority and prior baselines, and holdout ranking metrics.

`compare` benchmarks `logistic`, `calibrated_logistic`, and `hist_gbdt` on
the exact same split and CV folds, estimates paired bootstrap 95% CIs and
two-sided p-values against the reference model, selects the winning model
strictly by CV average precision (never test metrics), and writes
`comparison.md`, `comparison.json`, `model.joblib`, and `metrics.json`
atomically. Use a fresh directory for each run. `python main.py` still
trains the default balanced logistic regression model from
`data/telecom_churn.csv` and creates a new run under `artifacts/`. Load
models you trust and use the same project code and dependency versions for
training and scoring.

Both commands read UTF-8 (including UTF-8 BOM) CSVs while keeping literal
tokens like `NA` intact, and require a unique, nonblank `customer_id` per
customer after training removes identical rows across the normalized ID,
features, label (and timestamp column for temporal splits). The
[feature lists](data_clean.py) define the 15 required predictors. Blank
feature values are accepted and numeric values must be finite (booleans are
rejected). Training requires `churn` with values `0` or `1`. Batch scoring
ignores extra columns, including `churn` and `signup_date`.

Predictions contain `customer_id`, `churn_score`, and one-based `rank`.
Scores are sorted in descending order, with customer ID breaking ties. When
`--report` is passed to `predict`, an atomic JSON audit records input/model
SHA-256 hashes, per-feature missing rates, unseen category counts, score
quantiles, and—when a sibling `metrics.json` (or `--reference-metrics`) is
present—per-feature/score **PSI drift** and drift alerts. For the default
`logistic` model, treat `churn_score` as a ranking signal for outreach; use
`--model-type calibrated_logistic` when calibrated probabilities are needed.

## Evaluation

The input contained 50,200 rows and 50,000 unique customers after deduplication.
A stratified 80/20 split with seed 42 yielded 40,000 training and 10,000 test
customers. The test churn rate was **10.18%**. Median imputation, missing-value
indicators, one-hot encoding, and scaling are fitted inside each training
fold. The final saved model is fitted on the 40,000 training customers.
Five-fold training CV yielded AP **0.3418 ± 0.0143** (mean ± standard deviation).

| Model | Test accuracy | ROC-AUC | Average precision (AP) | Churn recall | Churn precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| Most-frequent baseline | 89.82% | 0.5000 | 0.1018 | 0.00% | 0.00% |
| Balanced logistic regression | 71.09% | 0.7712 | 0.3314 | 67.88% | 21.23% |

Accuracy, recall, and precision for logistic regression use the default
0.5 decision threshold. For a fixed outreach budget, the same test set
gives the following results when ranked by score.

| Share selected | Customers | Observed churners | Precision at K | Recall at K | Lift |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5% | 500 | 227 | 45.40% | 22.30% | 4.46× |
| 10% | 1,000 | 347 | 34.70% | 34.09% | 3.41× |
| 20% | 2,000 | 519 | 25.95% | 50.98% | 2.55× |

These results come from a random holdout of synthetic customer data.
A production rollout would need a time-based evaluation with known feature
availability and a controlled test to measure retention impact.

## Tests

```bash
python -m unittest discover -s tests -v
```
