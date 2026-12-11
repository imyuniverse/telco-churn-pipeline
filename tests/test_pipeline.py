import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from data_clean import NUMERIC_FEATURES
from model_train import RANDOM_STATE, TEST_SIZE, build_model, train_model


REPO_ROOT = Path(__file__).resolve().parents[1]


def customer_fixture():
    count = 60
    columns = {name: np.full(count, 1.0) for name in NUMERIC_FEATURES}
    return pd.DataFrame({
        **columns,
        "customer_id": [f"{index:04}" for index in range(count)],
        "age": np.arange(count, dtype=float) + 18,
        "region": [" South ", "SOUTH"] * (count // 2),
        "plan": ["Basic", "Premium"] * (count // 2),
        "churn": np.arange(count) % 2,
    })


class FitAudit(TransformerMixin, BaseEstimator):
    fitted_indices = []

    def fit(self, X, y=None):
        self.fitted_indices.append(set(X.index))
        return self

    def transform(self, X):
        return X


class PipelineTests(unittest.TestCase):
    def test_preprocessing_fits_on_training_rows_only(self):
        frame = customer_fixture()
        train_index, test_index = train_test_split(
            frame.index, test_size=TEST_SIZE, random_state=RANDOM_STATE,
            stratify=frame["churn"],
        )
        frame.loc[test_index, "age"] = 9999
        frame.loc[test_index, "plan"] = "Held-out plan"
        train_rows = set(train_index)

        FitAudit.fitted_indices.clear()
        audit_model = Pipeline([("audit", FitAudit()), *build_model().steps])
        with patch("model_train.build_model", return_value=audit_model):
            model, metrics = train_model(frame, return_metrics=True)

        fits = FitAudit.fitted_indices
        self.assertEqual(len(fits), 6)
        self.assertTrue(all(fit < train_rows for fit in fits[:5]))
        self.assertEqual(fits[-1], train_rows)
        self.assertTrue(all(sum(row not in fit for fit in fits[:5]) == 1 for row in train_rows))

        processor = model.named_steps["columntransformer"]
        imputer = processor.named_transformers_["numeric"].named_steps["simpleimputer"]
        self.assertEqual(imputer.statistics_[0], frame.loc[train_index, "age"].median())
        self.assertNotEqual(imputer.statistics_[0], frame["age"].median())
        encoder = processor.named_transformers_["categorical"].named_steps["onehotencoder"]
        self.assertEqual(encoder.categories_[0].tolist(), ["south"])
        self.assertNotIn("held-out plan", encoder.categories_[1])
        self.assertEqual(metrics["evaluation"]["test_rows"], 12)

    def test_training_rejects_invalid_targets_and_conflicting_customers(self):
        frame = customer_fixture()
        for label in (np.nan, 2):
            invalid = frame.copy()
            invalid.loc[0, "churn"] = label
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, "churn must be"):
                train_model(invalid)
        duplicate = frame.iloc[[0]].assign(churn=1)
        with self.assertRaisesRegex(ValueError, "single customer row"):
            train_model(pd.concat([frame, duplicate], ignore_index=True))

    def test_batch_cli_scores_unlabeled_rows_with_missing_and_unseen_values(self):
        frame = customer_fixture()
        with tempfile.TemporaryDirectory() as temp_dir:
            work = Path(temp_dir)

            def run_cli(*args, check=True):
                return subprocess.run(
                    [sys.executable, str(REPO_ROOT / "main.py"), *args],
                    cwd=work, capture_output=True, text=True, check=check,
                )

            training_csv = work / "train.csv"
            pd.concat([frame, frame.iloc[[0]]]).to_csv(training_csv, index=False)
            run_cli("train", "--input", "train.csv", "--output-dir", "run")
            metrics = json.loads((work / "run/metrics.json").read_text())
            self.assertEqual(metrics["data"]["input_rows"], 61)
            self.assertEqual(metrics["data"]["unique_customers"], 60)
            batch = frame.iloc[[2, 2]].drop(columns="churn").assign(
                customer_id=["0002", "0001"], age=np.nan,
                region=" ", plan=" Unseen Plan ", irrelevant="ignored",
            )
            batch.to_csv(work / "batch.csv", index=False)
            run_cli("predict", "--input", "batch.csv", "--model", "run/model.joblib",
                    "--output", "predictions.csv")
            predictions = pd.read_csv(work / "predictions.csv", dtype={"customer_id": str})
            self.assertEqual(predictions.columns.tolist(), ["customer_id", "churn_score", "rank"])
            self.assertEqual(predictions["customer_id"].tolist(), ["0001", "0002"])
            self.assertEqual(predictions["rank"].tolist(), [1, 2])
            self.assertTrue(predictions["churn_score"].between(0, 1).all())
            self.assertEqual(predictions["churn_score"].nunique(), 1)

            batch.drop(columns="age").to_csv(work / "missing_column.csv", index=False)
            invalid = run_cli(
                "predict", "--input", "missing_column.csv", "--model", "run/model.joblib",
                "--output", "invalid.csv", check=False,
            )
            self.assertEqual(invalid.returncode, 2)
            self.assertIn("Missing required columns: age", invalid.stderr)
            self.assertFalse((work / "invalid.csv").exists())


if __name__ == "__main__":
    unittest.main()
