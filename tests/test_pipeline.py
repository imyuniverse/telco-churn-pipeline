import io
import json
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from data_clean import (
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    clean_data,
    normalize_features,
    read_customer_csv,
    validate_customers,
)
from model_train import (
    RANDOM_STATE,
    TEST_SIZE,
    audit_scoring_batch,
    build_model,
    compare_models,
    evaluate_profit_at_threshold,
    expected_calibration_error,
    format_comparison_markdown,
    predict_churn_scores,
    ranking_metrics,
    select_f1_threshold,
    select_profit_threshold,
    train_model,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def customer_fixture(count=60):
    columns = {name: np.full(count, 1.0) for name in NUMERIC_FEATURES}
    return pd.DataFrame({
        **columns,
        "customer_id": [f"{index:04}" for index in range(count)],
        "age": np.arange(count, dtype=float) + 18,
        "region": [" South ", "SOUTH"] * (count // 2),
        "plan": ["Basic", "Premium"] * (count // 2),
        "churn": np.arange(count) % 2,
    })


def imbalanced_signal_fixture(count=200):
    rng = np.random.default_rng(RANDOM_STATE)
    columns = {name: rng.normal(0.0, 1.0, size=count) for name in NUMERIC_FEATURES}
    tickets = rng.poisson(2.0, size=count).astype(float)
    columns["support_tickets_90d"] = tickets
    logits = -2.6 + 0.9 * tickets + 0.6 * columns["payment_failures_12m"]
    probs = 1.0 / (1.0 + np.exp(-logits))
    churn = (rng.random(count) < probs).astype(int)
    dates = pd.date_range("2025-01-01", periods=count, freq="D").strftime("%Y-%m-%d")
    return pd.DataFrame({
        **columns,
        "customer_id": [f"C{index:04}" for index in range(count)],
        "region": rng.choice(["North", "South", "East"], size=count),
        "plan": rng.choice(["Basic", "Standard", "Premium"], size=count),
        "signup_date": dates,
        "churn": churn,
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
        self.assertEqual(processor.feature_names_in_.tolist(), list(FEATURE_COLUMNS))
        imputer = processor.named_transformers_["numeric"].named_steps["simpleimputer"]
        self.assertEqual(imputer.statistics_[0], frame.loc[train_index, "age"].median())
        self.assertNotEqual(imputer.statistics_[0], frame["age"].median())
        encoder = processor.named_transformers_["categorical"]
        self.assertEqual(encoder.categories_[0].tolist(), ["south"])
        self.assertNotIn("held-out plan", encoder.categories_[1])

        self.assertEqual(metrics["evaluation"]["test_rows"], 12)
        self.assertEqual(len(metrics["evaluation"]["cv_roc_auc"]["fold_scores"]), 5)
        self.assertIn("cv_ece", metrics["evaluation"])
        self.assertIn("oof_f1_threshold_selection", metrics["evaluation"])
        self.assertIn("dummy_prior", metrics["test"])
        self.assertIn("selected_model_at_oof_f1_threshold", metrics["test"])
        for key in ("brier_score", "log_loss", "ece", "f1", "mean_predicted_score"):
            self.assertIn(key, metrics["test"]["balanced_logistic_regression"])
            self.assertIn(key, metrics["test"]["dummy_prior"])
        self.assertTrue(metrics["model_diagnostics"]["converged"])
        self.assertEqual(metrics["model_diagnostics"]["n_features_in"], len(FEATURE_COLUMNS))
        self.assertIn("feature_effects", metrics)

    def test_training_rejects_invalid_targets_and_deduplicates_canonical_rows(self):
        frame = customer_fixture()
        for label in (np.nan, 2, -1, 0.5, True, False, np.inf, ""):
            invalid = frame.copy()
            invalid["churn"] = invalid["churn"].astype(object)
            invalid.loc[0, "churn"] = label
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, "churn must be"):
                train_model(invalid)

        conflicting = frame.iloc[[0]].assign(churn=1)
        with self.assertRaisesRegex(ValueError, "single customer row"):
            train_model(pd.concat([frame, conflicting], ignore_index=True))

        semantic_dup = frame.iloc[[0]].copy()
        semantic_dup["customer_id"] = " 0000 "
        semantic_dup["region"] = "south"
        semantic_dup["age"] = " 18 "
        validated = validate_customers(pd.concat([frame, semantic_dup]), training=True)
        self.assertEqual(len(validated), len(frame))

    def test_data_cleaning_and_feature_validation_edge_cases(self):
        frame = customer_fixture()

        dup_col = pd.concat([frame, frame[["age"]]], axis=1)
        with self.assertRaisesRegex(ValueError, "Duplicate column names"):
            validate_customers(dup_col, training=True)

        for bad_val in (np.inf, -np.inf, "not_a_number", True):
            bad = frame.copy()
            bad["age"] = bad["age"].astype(object)
            bad.loc[0, "age"] = bad_val
            with self.subTest(bad_val=bad_val), self.assertRaisesRegex(ValueError, "finite numbers"):
                normalize_features(bad)

        with tempfile.TemporaryDirectory() as temp_dir:
            bad_csv = Path(temp_dir) / "bad.csv"
            bad_df = frame.copy()
            bad_df["age"] = bad_df["age"].astype(str)
            bad_df.loc[0, "age"] = "oops"
            bad_df.to_csv(bad_csv, index=False)
            with self.assertRaisesRegex(ValueError, "finite numbers"):
                clean_data(bad_csv)

        # Fail fast before CV even when malformed value would land only in X_test
        _, test_index = train_test_split(
            frame.index, test_size=TEST_SIZE, random_state=RANDOM_STATE,
            stratify=frame["churn"],
        )
        bad_test = frame.copy()
        bad_test["age"] = bad_test["age"].astype(object)
        bad_test.loc[test_index[0], "age"] = "bad_test_value"
        with patch("model_train._evaluate_cv_and_oof") as mock_cv:
            with self.assertRaisesRegex(ValueError, "finite numbers"):
                train_model(bad_test)
            mock_cv.assert_not_called()

        # UTF-8 BOM stripped, literal "NA" preserved, and "__missing__" distinct from NaN
        bom_csv = ("\ufeff" + frame.iloc[:3].assign(
            region=["NA", "__missing__", ""],
        ).to_csv(index=False)).encode("utf-8")
        parsed = validate_customers(read_customer_csv(io.BytesIO(bom_csv)), training=True)
        self.assertEqual(parsed["region"].iloc[0], "na")
        self.assertEqual(parsed["region"].iloc[1], "__missing__")
        self.assertTrue(pd.isna(parsed["region"].iloc[2]))

    def test_all_missing_numeric_and_categorical_columns_train_and_predict_cleanly(self):
        frame = customer_fixture()
        frame["age"] = np.nan
        frame["region"] = ""
        frame["plan"] = "   "

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model, metrics = train_model(frame, return_metrics=True)
            feature_only = customer_fixture().iloc[:4].loc[:, list(FEATURE_COLUMNS)]
            with_extra = customer_fixture().iloc[:4].assign(signup_date="2026-01-01")
            scores_a = predict_churn_scores(model, feature_only)
            scores_b = predict_churn_scores(model, with_extra)

        self.assertEqual(len(caught), 0)
        self.assertTrue(np.allclose(scores_a, scores_b))
        self.assertTrue(((scores_a >= 0.0) & (scores_a <= 1.0)).all())
        self.assertGreater(metrics["model_diagnostics"]["n_features_transformed"], 0)

    def test_calibrated_logistic_improves_calibration_and_reports_feature_effects(self):
        frame = imbalanced_signal_fixture(count=240)
        _, raw_metrics = train_model(frame, return_metrics=True, model_type="logistic")
        cal_model, cal_metrics = train_model(
            frame, return_metrics=True, model_type="calibrated_logistic",
        )

        raw_report = raw_metrics["test"]["balanced_logistic_regression"]
        cal_report = cal_metrics["test"]["calibrated_logistic_regression"]
        self.assertLess(cal_report["ece"], raw_report["ece"])
        self.assertLess(cal_report["brier_score"], raw_report["brier_score"])
        self.assertTrue(cal_metrics["model_diagnostics"]["calibrated"])
        self.assertIn("feature_effects", cal_metrics)
        top_drivers = [item["feature"] for item in cal_metrics["feature_effects"]["top_churn_drivers"]]
        self.assertIn("numeric__support_tickets_90d", top_drivers)

        scores = predict_churn_scores(cal_model, frame.iloc[:5].loc[:, list(FEATURE_COLUMNS)])
        self.assertTrue(((scores >= 0.0) & (scores <= 1.0)).all())

    def test_hist_gbdt_handles_missing_and_unseen_values_without_warnings(self):
        frame = imbalanced_signal_fixture(count=150)
        frame.loc[:15, "age"] = np.nan
        frame["monthly_charges"] = np.nan
        frame.loc[:10, "region"] = ""

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model, metrics = train_model(frame, return_metrics=True, model_type="hist_gbdt")
            batch = frame.iloc[:5].loc[:, list(FEATURE_COLUMNS)].assign(plan="Enterprise")
            scores = predict_churn_scores(model, batch)

        self.assertEqual(len(caught), 0)
        self.assertEqual(metrics["model_diagnostics"]["classifier"], "HistGradientBoostingClassifier")
        self.assertNotIn("feature_effects", metrics)
        self.assertIn("hist_gradient_boosting", metrics["test"])
        self.assertTrue(((scores >= 0.0) & (scores <= 1.0)).all())

    def test_temporal_split_enforces_chronological_holdout_and_expanding_cv(self):
        frame = customer_fixture(count=120)
        dates = pd.date_range("2025-01-01", periods=120, freq="D").strftime("%Y-%m-%d")
        frame["signup_date"] = dates
        # Reverse row order to verify chronological sorting is performed explicitly
        shuffled = frame.iloc[::-1].reset_index(drop=True)

        FitAudit.fitted_indices.clear()
        audit_model = Pipeline([("audit", FitAudit()), *build_model().steps])
        with patch("model_train.build_model", return_value=audit_model):
            _, metrics = train_model(
                shuffled, return_metrics=True, split_strategy="temporal", time_column="signup_date",
            )

        eval_meta = metrics["evaluation"]
        self.assertEqual(eval_meta["split_strategy"], "temporal")
        self.assertEqual(eval_meta["cv_strategy"], "TimeSeriesSplit")
        self.assertLess(eval_meta["train_time_range"][1], eval_meta["test_time_range"][0])
        self.assertFalse(eval_meta["boundary_timestamp_overlap"])

        # Expanding-window CV: each fold strictly expands the prior training window, never touches test
        fits = FitAudit.fitted_indices
        self.assertEqual(len(fits), 6)
        train_size = eval_meta["train_rows"]
        for fold_idx in range(4):
            self.assertLess(fits[fold_idx], fits[fold_idx + 1])
        self.assertEqual(fits[-1], set(range(train_size)))

        bad_time = shuffled.copy()
        bad_time.loc[0, "signup_date"] = "not-a-date"
        with self.assertRaisesRegex(ValueError, "valid timestamps"):
            train_model(bad_time, split_strategy="temporal", time_column="signup_date")

        with self.assertRaisesRegex(ValueError, "reserved column"):
            train_model(shuffled, split_strategy="temporal", time_column="age")

    def test_expected_calibration_error_and_f1_threshold_math(self):
        self.assertAlmostEqual(
            expected_calibration_error([0, 0, 1, 1], [0.0, 0.0, 1.0, 1.0]), 0.0,
        )
        self.assertAlmostEqual(
            expected_calibration_error([0, 0, 0, 0], [0.5, 0.5, 0.5, 0.5]), 0.5,
        )
        selected = select_f1_threshold([0, 0, 0, 1, 1], [0.1, 0.2, 0.3, 0.8, 0.9])
        self.assertAlmostEqual(selected["oof_f1"], 1.0)
        self.assertGreater(selected["threshold"], 0.3)
        self.assertLessEqual(selected["threshold"], 0.8)

    def test_training_rejects_insufficient_class_counts(self):
        single_class = customer_fixture().assign(churn=0)
        with self.assertRaisesRegex(ValueError, "at least six"):
            train_model(single_class)

        too_few_minority = customer_fixture().assign(churn=0)
        too_few_minority.loc[:4, "churn"] = 1
        with self.assertRaisesRegex(ValueError, "at least six"):
            train_model(too_few_minority)

        balanced_twelve = customer_fixture(count=12)
        with self.assertRaisesRegex(ValueError, "five training folds"):
            train_model(balanced_twelve)

    def test_ranking_metrics_positional_alignment_and_validation(self):
        ids = [f"C{idx:02}" for idx in range(20)]
        y_true = pd.Series([1, 1, 1, 1] + [0] * 16, index=np.arange(100, 120))
        scores = np.linspace(0.95, 0.05, 20)
        top_k = ranking_metrics(ids, y_true, scores)

        self.assertEqual([item["customers"] for item in top_k], [1, 2, 4])
        self.assertEqual([item["true_positives"] for item in top_k], [1, 2, 4])
        self.assertTrue(all(item["precision"] == 1.0 for item in top_k))
        self.assertEqual([item["recall"] for item in top_k], [0.25, 0.5, 1.0])
        self.assertTrue(all(np.isclose(item["lift"], 5.0) for item in top_k))

        with self.assertRaisesRegex(ValueError, "positive label"):
            ranking_metrics(ids, np.zeros(20, dtype=int), scores)
        with self.assertRaisesRegex(ValueError, "equal length"):
            ranking_metrics(ids[:-1], y_true, scores)
        with self.assertRaisesRegex(ValueError, "finite"):
            ranking_metrics(ids, y_true, np.where(np.arange(20) == 0, np.nan, scores))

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
            self.assertIn("cv_roc_auc", metrics["evaluation"])
            self.assertIn("model_diagnostics", metrics)

            batch = frame.iloc[[2, 2]].drop(columns="churn").assign(
                customer_id=["0002", "0001"], age=np.nan,
                region=" ", plan=" Unseen Plan ", irrelevant="ignored",
            )
            batch.to_csv(work / "batch.csv", index=False)
            run_cli(
                "predict", "--input", "batch.csv", "--model", "run/model.joblib",
                "--output", "predictions.csv", "--report", "scoring_report.json",
            )
            predictions = pd.read_csv(work / "predictions.csv", dtype={"customer_id": str})
            self.assertEqual(predictions.columns.tolist(), ["customer_id", "churn_score", "rank"])
            self.assertEqual(predictions["customer_id"].tolist(), ["0001", "0002"])
            self.assertEqual(predictions["rank"].tolist(), [1, 2])
            self.assertTrue(predictions["churn_score"].between(0, 1).all())
            self.assertEqual(predictions["churn_score"].nunique(), 1)

            report = json.loads((work / "scoring_report.json").read_text())
            self.assertEqual(report["rows_scored"], 2)
            self.assertEqual(report["missing_rates"]["age"], 1.0)
            self.assertEqual(report["unseen_categories"]["plan"]["count"], 2)
            self.assertEqual(report["unseen_categories"]["plan"]["examples"], ["unseen plan"])
            self.assertEqual(len(report["input"]["sha256"]), 64)
            self.assertEqual(len(report["model"]["sha256"]), 64)

            batch.drop(columns="age").to_csv(work / "missing_column.csv", index=False)
            invalid = run_cli(
                "predict", "--input", "missing_column.csv", "--model", "run/model.joblib",
                "--output", "invalid.csv", check=False,
            )
            self.assertEqual(invalid.returncode, 2)
            self.assertIn("Missing required columns: age", invalid.stderr)
            self.assertFalse((work / "invalid.csv").exists())

    def test_cli_guards_and_advanced_flags(self):
        frame = imbalanced_signal_fixture(count=180)
        with tempfile.TemporaryDirectory() as temp_dir:
            work = Path(temp_dir)

            def run_cli(*args):
                return subprocess.run(
                    [sys.executable, str(REPO_ROOT / "main.py"), *args],
                    cwd=work, capture_output=True, text=True, check=False,
                )

            train_csv = work / "train.csv"
            frame.to_csv(train_csv, index=False)
            ok = run_cli(
                "train", "--input", "train.csv", "--output-dir", "run",
                "--model-type", "calibrated_logistic", "--split-strategy", "temporal",
                "--time-column", "signup_date",
            )
            self.assertEqual(ok.returncode, 0, msg=ok.stderr)
            metrics = json.loads((work / "run/metrics.json").read_text())
            self.assertEqual(metrics["evaluation"]["model_type"], "calibrated_logistic")
            self.assertEqual(metrics["evaluation"]["split_strategy"], "temporal")

            # --time-column rejected for stratified split
            bad_flag = run_cli(
                "train", "--input", "train.csv", "--output-dir", "run_bad_flag",
                "--split-strategy", "stratified", "--time-column", "signup_date",
            )
            self.assertEqual(bad_flag.returncode, 2)
            self.assertIn("--time-column", bad_flag.stderr)

            # Existing output dir refused
            dup_dir = run_cli("train", "--input", "train.csv", "--output-dir", "run")
            self.assertEqual(dup_dir.returncode, 2)
            self.assertIn("already exists", dup_dir.stderr)

            # File as parent directory refused
            bad_parent = run_cli("train", "--input", "train.csv", "--output-dir", "train.csv/sub")
            self.assertEqual(bad_parent.returncode, 2)
            self.assertIn("parent is not a directory", bad_parent.stderr)

            # Empty CSV refused cleanly
            (work / "empty.csv").write_text("", encoding="utf-8")
            empty = run_cli("train", "--input", "empty.csv", "--output-dir", "run_empty")
            self.assertEqual(empty.returncode, 2)
            self.assertNotIn("Traceback", empty.stderr)

            batch_csv = work / "batch.csv"
            frame.drop(columns="churn").iloc[:5].to_csv(batch_csv, index=False)

            # Output colliding with input, model, or existing directory
            for bad_out in ("batch.csv", "run/model.joblib", "run"):
                res = run_cli("predict", "--input", "batch.csv", "--model", "run/model.joblib",
                              "--output", bad_out)
                self.assertEqual(res.returncode, 2)
                self.assertNotIn("Traceback", res.stderr)

            # Report path colliding with output path refused
            bad_report = run_cli(
                "predict", "--input", "batch.csv", "--model", "run/model.joblib",
                "--output", "pred.csv", "--report", "pred.csv",
            )
            self.assertEqual(bad_report.returncode, 2)
            self.assertIn("Scoring report path", bad_report.stderr)

            # Duplicate customer_id in batch refused
            pd.concat([frame.iloc[[0]], frame.iloc[[0]]]).drop(columns="churn").to_csv(
                work / "dup_batch.csv", index=False,
            )
            dup_batch = run_cli("predict", "--input", "dup_batch.csv", "--model", "run/model.joblib",
                                "--output", "out_dup.csv")
            self.assertEqual(dup_batch.returncode, 2)
            self.assertIn("single customer row", dup_batch.stderr)

            # Corrupt joblib and non-model joblib return clean exit code 2 without traceback
            (work / "corrupt.joblib").write_text("not a pickle", encoding="utf-8")
            corrupt = run_cli("predict", "--input", "batch.csv", "--model", "corrupt.joblib",
                              "--output", "out_corrupt.csv")
            self.assertEqual(corrupt.returncode, 2)
            self.assertIn("Could not load model artifact", corrupt.stderr)
            self.assertNotIn("Traceback", corrupt.stderr)

            joblib.dump({"not": "a model"}, work / "dict.joblib")
            wrong_obj = run_cli("predict", "--input", "batch.csv", "--model", "dict.joblib",
                                "--output", "out_dict.csv")
            self.assertEqual(wrong_obj.returncode, 2)
            self.assertIn("binary classifier", wrong_obj.stderr)
            self.assertNotIn("Traceback", wrong_obj.stderr)

    def test_business_profit_thresholding_and_validation(self):
        y_true = np.array([0, 0, 0, 1, 1])
        scores = np.array([0.05, 0.15, 0.25, 0.70, 0.90])
        selected = select_profit_threshold(y_true, scores, contact_cost=10.0, retention_value=100.0)
        self.assertAlmostEqual(selected["bayes_calibrated_threshold"], 0.10)
        # Contacting only the 2 true positives yields 2*100 - 2*10 = 180 net profit (ROI = 9.0)
        self.assertAlmostEqual(selected["oof_net_profit"], 180.0)
        self.assertAlmostEqual(selected["oof_roi"], 9.0)

        eval_profit = evaluate_profit_at_threshold(
            y_true, scores, threshold=selected["threshold"],
            contact_cost=10.0, retention_value=100.0,
        )
        self.assertEqual(eval_profit["saved_churners"], 2)
        self.assertEqual(eval_profit["contacted_customers"], 2)

        frame = imbalanced_signal_fixture(count=180)
        _, metrics = train_model(
            frame, return_metrics=True, contact_cost=10.0, retention_value=150.0,
        )
        self.assertIn("oof_profit_threshold_selection", metrics["evaluation"])
        self.assertIn("business_profit_at_oof_threshold", metrics["test"])
        self.assertIn("business_profit_at_bayes_threshold", metrics["test"])

        for bad_kwargs in (
            {"contact_cost": 10.0},
            {"retention_value": 100.0},
            {"contact_cost": 0.0, "retention_value": 100.0},
            {"contact_cost": 100.0, "retention_value": 100.0},
            {"contact_cost": -5.0, "retention_value": 50.0},
        ):
            with self.subTest(bad_kwargs=bad_kwargs), self.assertRaises(ValueError):
                train_model(frame, **bad_kwargs)

    def test_compare_models_paired_bootstrap_and_cv_selection(self):
        frame = imbalanced_signal_fixture(count=200)
        best_model, best_metrics, comparison = compare_models(
            frame,
            model_types=("logistic", "calibrated_logistic", "hist_gbdt"),
            contact_cost=10.0,
            retention_value=150.0,
            n_bootstrap=40,
        )
        expected_winner = max(
            comparison["models"],
            key=lambda name: comparison["models"][name]["cv_average_precision"]["mean"],
        )
        self.assertEqual(comparison["best_model_type"], expected_winner)
        self.assertEqual(best_metrics["evaluation"]["model_type"], expected_winner)
        self.assertIn("training_reference", best_metrics)

        bootstrap = comparison["bootstrap"]
        self.assertEqual(bootstrap["reference_model"], "logistic")
        self.assertGreaterEqual(bootstrap["n_bootstrap"], 10)
        for name in ("logistic", "calibrated_logistic", "hist_gbdt"):
            ap_ci = bootstrap["models"][name]["average_precision"]
            self.assertLessEqual(ap_ci["ci95_low"], ap_ci["ci95_high"])
            if name != "logistic":
                delta = bootstrap["models"][name]["paired_vs_reference"]
                self.assertGreaterEqual(delta["two_sided_ap_p_value"], 0.0)
                self.assertLessEqual(delta["two_sided_ap_p_value"], 1.0)

        scores = predict_churn_scores(best_model, frame.iloc[:5].loc[:, list(FEATURE_COLUMNS)])
        self.assertTrue(((scores >= 0.0) & (scores <= 1.0)).all())

        markdown = format_comparison_markdown(comparison)
        self.assertIn("# Model Comparison Report", markdown)
        self.assertIn("`logistic`", markdown)
        self.assertIn("`calibrated_logistic`", markdown)
        self.assertIn("`hist_gbdt`", markdown)

    def test_psi_drift_detection_separates_stable_and_shifted_batches(self):
        frame = imbalanced_signal_fixture(count=200)
        model, metrics = train_model(frame, return_metrics=True)
        reference = metrics["training_reference"]

        in_dist = validate_customers(frame.drop(columns="churn"))
        in_scores = predict_churn_scores(model, in_dist.loc[:, list(FEATURE_COLUMNS)])
        stable_report = audit_scoring_batch(model, in_dist, in_scores, reference_profile=reference)
        self.assertEqual(stable_report["drift"]["score_psi"]["status"], "stable")
        self.assertEqual(stable_report["drift"]["alerts"], [])

        shifted = in_dist.copy()
        shifted["age"] = shifted["age"] + 50.0
        shifted["support_tickets_90d"] = shifted["support_tickets_90d"] + 20.0
        shifted.loc[:100, "monthly_charges"] = np.nan
        shifted["region"] = "mars"
        shifted_scores = predict_churn_scores(model, shifted.loc[:, list(FEATURE_COLUMNS)])
        drift_report = audit_scoring_batch(model, shifted, shifted_scores, reference_profile=reference)
        alert_types = {alert["type"] for alert in drift_report["drift"]["alerts"]}
        self.assertIn("feature_psi", alert_types)
        self.assertIn("missing_rate_shift", alert_types)
        self.assertIn("unseen_categories", alert_types)
        self.assertEqual(drift_report["drift"]["feature_psi"]["age"]["status"], "significant")

    def test_cli_compare_and_predict_auto_drift_report(self):
        frame = imbalanced_signal_fixture(count=180)
        with tempfile.TemporaryDirectory() as temp_dir:
            work = Path(temp_dir)

            def run_cli(*args):
                return subprocess.run(
                    [sys.executable, str(REPO_ROOT / "main.py"), *args],
                    cwd=work, capture_output=True, text=True, check=False,
                )

            frame.to_csv(work / "train.csv", index=False)
            cmp_res = run_cli(
                "compare", "--input", "train.csv", "--output-dir", "cmp",
                "--models", "logistic", "calibrated_logistic",
                "--contact-cost", "10", "--retention-value", "150",
                "--bootstrap-samples", "30",
            )
            self.assertEqual(cmp_res.returncode, 0, msg=cmp_res.stderr)
            for fname in ("model.joblib", "metrics.json", "comparison.json", "comparison.md"):
                self.assertTrue((work / "cmp" / fname).is_file(), msg=f"Missing {fname}")

            shifted_batch = frame.drop(columns="churn").iloc[:30].copy()
            shifted_batch["age"] = shifted_batch["age"] + 40.0
            shifted_batch["plan"] = "Enterprise"
            shifted_batch.to_csv(work / "shifted.csv", index=False)

            pred_res = run_cli(
                "predict", "--input", "shifted.csv", "--model", "cmp/model.joblib",
                "--output", "preds.csv", "--report", "audit.json",
            )
            self.assertEqual(pred_res.returncode, 0, msg=pred_res.stderr)
            audit = json.loads((work / "audit.json").read_text())
            self.assertEqual(audit["reference_metrics_source"], "metrics.json")
            self.assertIn("drift", audit)
            self.assertEqual(audit["drift"]["feature_psi"]["age"]["status"], "significant")
            self.assertGreater(len(audit["drift"]["alerts"]), 0)

            # --reference-metrics without --report rejected cleanly
            bad_ref = run_cli(
                "predict", "--input", "shifted.csv", "--model", "cmp/model.joblib",
                "--output", "preds2.csv", "--reference-metrics", "cmp/metrics.json",
            )
            self.assertEqual(bad_ref.returncode, 2)
            self.assertIn("--reference-metrics requires --report", bad_ref.stderr)


if __name__ == "__main__":
    unittest.main()
