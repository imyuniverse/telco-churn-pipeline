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

## Train and batch predict

```bash
python main.py train --input data/telecom_churn.csv --output-dir artifacts/telco-v2
python main.py predict --input data/customers.csv --model artifacts/telco-v2/model.joblib --output artifacts/predictions.csv
```

Training writes a fitted preprocessing and model pipeline to `model.joblib`
and an evaluation report to `metrics.json`. The report records the input
checksum, package versions, split settings, per-fold scores, and holdout
metrics. Use a fresh directory for each run. `python main.py` still trains
from `data/telecom_churn.csv` and creates a new run under `artifacts/`.
Load models you trust and use the same project code and dependency versions
for training and scoring.

Both commands require a unique, nonblank `customer_id` per customer after
training removes identical rows across the ID, features and label. The
[feature lists](data_clean.py) define the 15 required predictors. Blank feature
values are accepted and numeric values must be finite. Training requires
`churn` with values `0` or `1`. Batch scoring ignores extra columns, including
`churn` and `signup_date`.

Predictions contain `customer_id`, `churn_score`, and one-based `rank`.
Scores are sorted in descending order, with customer ID breaking ties. Treat
the weighted model's score as a ranking signal for outreach.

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
