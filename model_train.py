import math
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from data_clean import (
    CATEGORICAL_FEATURES,
    DEFAULT_TIME_COLUMN,
    FEATURE_COLUMNS,
    ID_COLUMN,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    feature_missing_rates,
    normalize_features,
    validate_customers,
)
from evaluation import (
    BOOTSTRAP_SAMPLES,
    ECE_BINS,
    TOP_FRACTIONS,
    build_training_reference,
    classification_metrics,
    compute_drift_against_reference,
    evaluate_profit_at_threshold,
    expected_calibration_error,
    format_comparison_markdown,
    paired_bootstrap_comparison,
    rank_customers,
    ranking_metrics,
    select_f1_threshold,
    select_profit_threshold,
    validate_business_economics,
)


RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
CALIBRATION_CV_FOLDS = 3
MODEL_TYPES = ("logistic", "calibrated_logistic", "hist_gbdt")
SPLIT_STRATEGIES = ("stratified", "temporal")
REPORT_KEYS = {
    "logistic": "balanced_logistic_regression",
    "calibrated_logistic": "calibrated_logistic_regression",
    "hist_gbdt": "hist_gradient_boosting",
}


def build_model(
    model_type: str = "logistic",
    *,
    split_strategy: str = "stratified",
) -> Pipeline | CalibratedClassifierCV:
    """Build an end-to-end preprocessing and classification pipeline."""
    if model_type not in MODEL_TYPES:
        raise ValueError(f"Unsupported model_type '{model_type}'. Choose from: {', '.join(MODEL_TYPES)}")
    if split_strategy not in SPLIT_STRATEGIES:
        raise ValueError(
            f"Unsupported split_strategy '{split_strategy}'. Choose from: {', '.join(SPLIT_STRATEGIES)}"
        )

    if model_type == "logistic":
        numeric = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
            StandardScaler(),
        )
        preprocessing = ColumnTransformer([
            ("numeric", numeric, list(NUMERIC_FEATURES)),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), list(CATEGORICAL_FEATURES)),
        ])
        return make_pipeline(
            FunctionTransformer(normalize_features),
            preprocessing,
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE),
        )

    if model_type == "calibrated_logistic":
        inner_cv = (
            TimeSeriesSplit(n_splits=CALIBRATION_CV_FOLDS)
            if split_strategy == "temporal"
            else StratifiedKFold(
                n_splits=CALIBRATION_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE,
            )
        )
        return CalibratedClassifierCV(
            build_model("logistic", split_strategy=split_strategy),
            method="sigmoid",
            cv=inner_cv,
        )

    preprocessing = ColumnTransformer([
        ("numeric", "passthrough", list(NUMERIC_FEATURES)),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            list(CATEGORICAL_FEATURES),
        ),
    ])
    return make_pipeline(
        FunctionTransformer(normalize_features),
        preprocessing,
        HistGradientBoostingClassifier(
            class_weight="balanced",
            max_iter=200,
            max_depth=5,
            learning_rate=0.05,
            random_state=RANDOM_STATE,
        ),
    )


def predict_churn_scores(model: Any, features: pd.DataFrame) -> np.ndarray:
    """Run binary probability inference and verify finite positive-class scores in [0, 1]."""
    if not hasattr(model, "predict_proba") or not hasattr(model, "classes_"):
        raise ValueError("Loaded model must be a fitted binary classifier supporting predict_proba.")
    classes = list(model.classes_)
    if len(classes) != 2 or 1 not in classes:
        raise ValueError(f"Loaded model must predict binary classes containing 1; found {classes!r}.")
    positive_index = classes.index(1)
    probabilities = np.asarray(model.predict_proba(features), dtype="float64")
    if probabilities.ndim != 2 or probabilities.shape != (len(features), 2):
        raise ValueError("Model returned an unexpected probability matrix shape.")
    scores = probabilities[:, positive_index]
    if not np.isfinite(scores).all() or (scores < 0.0).any() or (scores > 1.0).any():
        raise ValueError("Model returned non-finite or out-of-range churn scores.")
    return scores


def _cv_summary(scores: Sequence[float]) -> dict[str, Any]:
    array = np.asarray(scores, dtype="float64")
    return {
        "fold_scores": [float(score) for score in array],
        "mean": float(array.mean()),
        "std": float(array.std()),
    }


def _extract_member_pipelines(model: Any) -> list[Pipeline]:
    if isinstance(model, CalibratedClassifierCV):
        return [
            item.estimator
            for item in getattr(model, "calibrated_classifiers_", [])
            if isinstance(item.estimator, Pipeline)
        ]
    if isinstance(model, Pipeline):
        return [model]
    return []


def _extract_known_categories(model: Any) -> dict[str, set[str]]:
    known: dict[str, set[str]] = {name: set() for name in CATEGORICAL_FEATURES}
    for pipeline in _extract_member_pipelines(model):
        processor = pipeline.named_steps.get("columntransformer")
        if processor is None or "categorical" not in processor.named_transformers_:
            continue
        encoder = processor.named_transformers_["categorical"]
        if isinstance(encoder, Pipeline) and "onehotencoder" in encoder.named_steps:
            encoder = encoder.named_steps["onehotencoder"]
        if not hasattr(encoder, "categories_"):
            continue
        for name, values in zip(CATEGORICAL_FEATURES, encoder.categories_):
            for value in values:
                if pd.notna(value):
                    known[name].add(str(value))
    return known


def audit_scoring_batch(
    model: Any,
    customers: pd.DataFrame,
    scores: Sequence[float] | np.ndarray,
    *,
    reference_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize batch quality, unseen categories, score distribution, and optional PSI drift."""
    score_array = np.asarray(scores, dtype="float64")
    known_categories = _extract_known_categories(model)
    unseen_summary: dict[str, dict[str, Any]] = {}
    for name in CATEGORICAL_FEATURES:
        non_null = customers[name].dropna().astype(str)
        known = known_categories.get(name, set())
        if known:
            unseen_mask = ~non_null.isin(known)
            unseen_values = non_null[unseen_mask]
            unseen_count = int(len(unseen_values))
            examples = sorted(set(unseen_values.tolist()))[:10]
        else:
            unseen_count = 0
            examples = []
        unseen_summary[name] = {
            "count": unseen_count,
            "rate": float(unseen_count / len(customers)) if len(customers) else 0.0,
            "examples": examples,
        }

    quantiles = np.quantile(score_array, [0.10, 0.50, 0.90, 0.95])
    report: dict[str, Any] = {
        "rows_scored": int(len(customers)),
        "missing_rates": feature_missing_rates(customers),
        "unseen_categories": unseen_summary,
        "score_summary": {
            "min": float(score_array.min()),
            "p10": float(quantiles[0]),
            "p50": float(quantiles[1]),
            "p90": float(quantiles[2]),
            "p95": float(quantiles[3]),
            "max": float(score_array.max()),
            "mean": float(score_array.mean()),
            "std": float(score_array.std()),
        },
    }
    if reference_profile is not None:
        drift = compute_drift_against_reference(customers, score_array, reference_profile)
        for name, info in unseen_summary.items():
            if info["count"] > 0:
                drift["alerts"].append({
                    "feature": name,
                    "type": "unseen_categories",
                    "value": info["rate"],
                })
        report["drift"] = drift
    return report


def _model_diagnostics(model: Any, model_type: str) -> dict[str, Any]:
    pipelines = _extract_member_pipelines(model)
    if not pipelines:
        return {
            "model_type": model_type,
            "classifier": type(model).__name__,
            "converged": True,
            "n_features_in": len(FEATURE_COLUMNS),
        }

    first = pipelines[0]
    processor = first.named_steps["columntransformer"]
    transformed_names = [str(name) for name in processor.get_feature_names_out()]

    if "logisticregression" in first.named_steps:
        iters = [int(np.max(pipe.named_steps["logisticregression"].n_iter_)) for pipe in pipelines]
        max_iter = int(first.named_steps["logisticregression"].max_iter)
        return {
            "model_type": model_type,
            "classifier": (
                "CalibratedLogisticRegression"
                if model_type == "calibrated_logistic"
                else "LogisticRegression"
            ),
            "calibrated": model_type == "calibrated_logistic",
            "n_estimators": len(pipelines),
            "n_iter": max(iters),
            "max_iter": max_iter,
            "converged": max(iters) < max_iter,
            "n_features_in": len(FEATURE_COLUMNS),
            "n_features_transformed": len(transformed_names),
        }

    clf = first.named_steps["histgradientboostingclassifier"]
    return {
        "model_type": model_type,
        "classifier": type(clf).__name__,
        "calibrated": False,
        "n_estimators": 1,
        "n_iter": int(clf.n_iter_),
        "max_iter": int(clf.max_iter),
        "converged": True,
        "n_features_in": len(FEATURE_COLUMNS),
        "n_features_transformed": len(transformed_names),
    }


def _feature_effects(model: Any, *, top_n: int = 8) -> dict[str, Any] | None:
    """Extract standardized linear feature weights when the model is linear (or calibrated linear)."""
    pipelines = _extract_member_pipelines(model)
    if not pipelines or "logisticregression" not in pipelines[0].named_steps:
        return None

    weight_sums: dict[str, list[float]] = {}
    for pipe in pipelines:
        names = [str(name) for name in pipe.named_steps["columntransformer"].get_feature_names_out()]
        weights = pipe.named_steps["logisticregression"].coef_[0]
        for name, weight in zip(names, weights):
            weight_sums.setdefault(name, []).append(float(weight))

    averaged = [
        {"feature": name, "weight": float(np.mean(vals))}
        for name, vals in weight_sums.items()
    ]
    positive = sorted(
        (item for item in averaged if item["weight"] > 0),
        key=lambda item: (-item["weight"], item["feature"]),
    )[:top_n]
    negative = sorted(
        (item for item in averaged if item["weight"] < 0),
        key=lambda item: (item["weight"], item["feature"]),
    )[:top_n]
    return {
        "method": "standardized_logistic_coefficients",
        "top_churn_drivers": positive,
        "top_retention_drivers": negative,
    }


def _split_dataset(
    customers: pd.DataFrame,
    *,
    split_strategy: str,
    time_column: str | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, Any, dict[str, Any]]:
    if split_strategy == "stratified":
        X = customers.loc[:, list(FEATURE_COLUMNS)]
        y = customers[TARGET_COLUMN]
        if y.nunique() != 2 or y.value_counts().min() <= CV_FOLDS:
            raise ValueError("Training requires at least six distinct customers of each class.")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y,
        )
        if y_train.value_counts().min() < CV_FOLDS or y_test.nunique() != 2:
            raise ValueError("Both classes must support five training folds and a stratified test set.")
        cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        test_ids = customers.loc[X_test.index, ID_COLUMN]
        split_meta = {
            "split_strategy": "stratified",
            "cv_strategy": "StratifiedKFold",
        }
        return X_train, X_test, y_train, y_test, test_ids, cv, split_meta

    assert time_column is not None
    ordered = customers.sort_values(
        [time_column, ID_COLUMN], ascending=[True, True], kind="mergesort",
    ).reset_index(drop=True)
    test_count = math.ceil(len(ordered) * TEST_SIZE)
    train_count = len(ordered) - test_count
    if train_count <= CV_FOLDS or test_count < 2:
        raise ValueError("Temporal split requires enough rows for five expanding folds and a holdout window.")

    train_frame = ordered.iloc[:train_count]
    test_frame = ordered.iloc[train_count:]
    X_train = train_frame.loc[:, list(FEATURE_COLUMNS)]
    y_train = train_frame[TARGET_COLUMN]
    X_test = test_frame.loc[:, list(FEATURE_COLUMNS)]
    y_test = test_frame[TARGET_COLUMN]
    if y_train.nunique() != 2 or y_test.nunique() != 2:
        raise ValueError("Temporal split requires both churn classes in both training and test windows.")

    cv = TimeSeriesSplit(n_splits=CV_FOLDS)
    for train_idx, val_idx in cv.split(X_train, y_train):
        if y_train.iloc[train_idx].nunique() != 2 or y_train.iloc[val_idx].nunique() != 2:
            raise ValueError(
                "Temporal cross-validation requires both churn classes in every expanding fold."
            )

    train_times = train_frame[time_column]
    test_times = test_frame[time_column]
    split_meta = {
        "split_strategy": "temporal",
        "cv_strategy": "TimeSeriesSplit",
        "time_column": time_column,
        "train_time_range": [train_times.min().isoformat(), train_times.max().isoformat()],
        "test_time_range": [test_times.min().isoformat(), test_times.max().isoformat()],
        "boundary_timestamp_overlap": bool(train_times.max() == test_times.min()),
    }
    return X_train, X_test, y_train, y_test, test_frame[ID_COLUMN], cv, split_meta


def _evaluate_cv_and_oof(
    model: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: Any,
) -> tuple[dict[str, dict[str, Any]], np.ndarray, np.ndarray, dict[str, float]]:
    """Run CV once to compute fold metrics, OOF predictions, and F1-optimal threshold."""
    ap_scores: list[float] = []
    roc_scores: list[float] = []
    brier_scores: list[float] = []
    loss_scores: list[float] = []
    ece_scores: list[float] = []
    oof_y_parts: list[np.ndarray] = []
    oof_score_parts: list[np.ndarray] = []

    for train_idx, val_idx in cv.split(X_train, y_train):
        fold_model = clone(model)
        fold_model.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
        val_y = y_train.iloc[val_idx]
        val_scores = predict_churn_scores(fold_model, X_train.iloc[val_idx])
        ap_scores.append(float(average_precision_score(val_y, val_scores)))
        roc_scores.append(float(roc_auc_score(val_y, val_scores)))
        brier_scores.append(float(brier_score_loss(val_y, val_scores)))
        loss_scores.append(float(log_loss(val_y, val_scores, labels=[0, 1])))
        ece_scores.append(expected_calibration_error(val_y, val_scores))
        oof_y_parts.append(val_y.to_numpy(dtype="int64"))
        oof_score_parts.append(val_scores)

    oof_y = np.concatenate(oof_y_parts)
    oof_scores = np.concatenate(oof_score_parts)
    cv_metrics = {
        "cv_average_precision": _cv_summary(ap_scores),
        "cv_roc_auc": _cv_summary(roc_scores),
        "cv_brier_score": _cv_summary(brier_scores),
        "cv_log_loss": _cv_summary(loss_scores),
        "cv_ece": _cv_summary(ece_scores),
    }
    return cv_metrics, oof_y, oof_scores, select_f1_threshold(oof_y, oof_scores)


def _evaluate_baselines(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, dict[str, Any]]:
    most_frequent = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    prior_baseline = DummyClassifier(strategy="prior").fit(X_train, y_train)
    return {
        "dummy_most_frequent": classification_metrics(
            y_test,
            most_frequent.predict(X_test),
            predict_churn_scores(most_frequent, X_test),
        ),
        "dummy_prior": classification_metrics(
            y_test,
            prior_baseline.predict(X_test),
            predict_churn_scores(prior_baseline, X_test),
        ),
    }


def _fit_and_evaluate_candidate(
    *,
    model_type: str,
    split_strategy: str,
    input_rows: int,
    customers: pd.DataFrame,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    test_ids: pd.Series,
    cv: Any,
    split_meta: dict[str, Any],
    baselines: dict[str, dict[str, Any]],
    economics: tuple[float, float] | None,
) -> tuple[Pipeline | CalibratedClassifierCV, dict[str, Any], np.ndarray]:
    model = build_model(model_type, split_strategy=split_strategy)
    cv_metrics, oof_y, oof_scores, oof_threshold = _evaluate_cv_and_oof(model, X_train, y_train, cv)
    model.fit(X_train, y_train)

    scores = predict_churn_scores(model, X_test)
    default_labels = (scores >= 0.5).astype("int64")
    oof_labels = (scores >= oof_threshold["threshold"]).astype("int64")
    report_key = REPORT_KEYS[model_type]

    eval_section: dict[str, Any] = {
        "model_type": model_type,
        "selected_report_key": report_key,
        **split_meta,
        "random_state": RANDOM_STATE,
        "test_fraction": TEST_SIZE,
        "train_rows": len(y_train),
        "test_rows": len(y_test),
        "train_churn_rate": float(y_train.mean()),
        "test_churn_rate": float(y_test.mean()),
        "decision_threshold": 0.5,
        "oof_f1_threshold_selection": oof_threshold,
        "cv_folds": CV_FOLDS,
        **cv_metrics,
    }
    test_section: dict[str, Any] = {
        **baselines,
        report_key: classification_metrics(y_test, default_labels, scores),
        "selected_model_at_oof_f1_threshold": {
            "threshold": oof_threshold["threshold"],
            **classification_metrics(y_test, oof_labels, scores),
        },
        "top_k": ranking_metrics(test_ids, y_test, scores),
    }

    if economics is not None:
        cost, value = economics
        oof_profit = select_profit_threshold(
            oof_y, oof_scores, contact_cost=cost, retention_value=value,
        )
        eval_section["oof_profit_threshold_selection"] = oof_profit
        test_section["business_profit_at_oof_threshold"] = evaluate_profit_at_threshold(
            y_test, scores, threshold=oof_profit["threshold"],
            contact_cost=cost, retention_value=value,
        )
        test_section["business_profit_at_bayes_threshold"] = evaluate_profit_at_threshold(
            y_test, scores, threshold=oof_profit["bayes_calibrated_threshold"],
            contact_cost=cost, retention_value=value,
        )

    metrics: dict[str, Any] = {
        "data": {
            "input_rows": input_rows,
            "unique_customers": len(customers),
            "churn_rate": float(customers[TARGET_COLUMN].mean()),
            "missing_rates": feature_missing_rates(customers),
        },
        "evaluation": eval_section,
        "model_diagnostics": _model_diagnostics(model, model_type),
        "training_reference": build_training_reference(X_train, oof_scores),
        "test": test_section,
    }
    effects = _feature_effects(model)
    if effects is not None:
        metrics["feature_effects"] = effects
    return model, metrics, scores


def train_model(
    frame: pd.DataFrame,
    *,
    return_metrics: bool = False,
    model_type: str = "logistic",
    split_strategy: str = "stratified",
    time_column: str | None = None,
    contact_cost: float | None = None,
    retention_value: float | None = None,
) -> Pipeline | CalibratedClassifierCV | tuple[Pipeline | CalibratedClassifierCV, dict[str, Any]]:
    """Validate input, evaluate via stratified or temporal CV and holdout split, and fit the model."""
    if model_type not in MODEL_TYPES:
        raise ValueError(f"Unsupported model_type '{model_type}'. Choose from: {', '.join(MODEL_TYPES)}")
    if split_strategy not in SPLIT_STRATEGIES:
        raise ValueError(
            f"Unsupported split_strategy '{split_strategy}'. Choose from: {', '.join(SPLIT_STRATEGIES)}"
        )
    economics = validate_business_economics(contact_cost, retention_value)
    resolved_time_column = (
        (time_column or DEFAULT_TIME_COLUMN) if split_strategy == "temporal" else None
    )

    customers = validate_customers(frame, training=True, time_column=resolved_time_column)
    X_train, X_test, y_train, y_test, test_ids, cv, split_meta = _split_dataset(
        customers, split_strategy=split_strategy, time_column=resolved_time_column,
    )
    baselines = _evaluate_baselines(X_train, y_train, X_test, y_test)
    model, metrics, _ = _fit_and_evaluate_candidate(
        model_type=model_type,
        split_strategy=split_strategy,
        input_rows=len(frame),
        customers=customers,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        test_ids=test_ids,
        cv=cv,
        split_meta=split_meta,
        baselines=baselines,
        economics=economics,
    )
    return (model, metrics) if return_metrics else model


def compare_models(
    frame: pd.DataFrame,
    *,
    model_types: Sequence[str] = MODEL_TYPES,
    split_strategy: str = "stratified",
    time_column: str | None = None,
    contact_cost: float | None = None,
    retention_value: float | None = None,
    n_bootstrap: int = BOOTSTRAP_SAMPLES,
) -> tuple[Pipeline | CalibratedClassifierCV, dict[str, Any], dict[str, Any]]:
    """Benchmark candidate models on an identical split/CV with paired bootstrap CIs.

    Selects the winning model strictly by CV average precision (never holdout test metrics)
    to prevent test-set selection bias.
    """
    unique_types = list(dict.fromkeys(model_types))
    if not unique_types:
        raise ValueError("model_types must contain at least one model type.")
    invalid = [name for name in unique_types if name not in MODEL_TYPES]
    if invalid:
        raise ValueError(
            f"Unsupported model_types: {', '.join(invalid)}. Choose from: {', '.join(MODEL_TYPES)}"
        )
    if split_strategy not in SPLIT_STRATEGIES:
        raise ValueError(
            f"Unsupported split_strategy '{split_strategy}'. Choose from: {', '.join(SPLIT_STRATEGIES)}"
        )
    economics = validate_business_economics(contact_cost, retention_value)
    resolved_time_column = (
        (time_column or DEFAULT_TIME_COLUMN) if split_strategy == "temporal" else None
    )

    customers = validate_customers(frame, training=True, time_column=resolved_time_column)
    X_train, X_test, y_train, y_test, test_ids, cv, split_meta = _split_dataset(
        customers, split_strategy=split_strategy, time_column=resolved_time_column,
    )
    baselines = _evaluate_baselines(X_train, y_train, X_test, y_test)

    fitted_models: dict[str, Pipeline | CalibratedClassifierCV] = {}
    full_metrics: dict[str, dict[str, Any]] = {}
    test_scores: dict[str, np.ndarray] = {}
    summaries: dict[str, dict[str, Any]] = {}

    for m_type in unique_types:
        model, metrics, scores = _fit_and_evaluate_candidate(
            model_type=m_type,
            split_strategy=split_strategy,
            input_rows=len(frame),
            customers=customers,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            test_ids=test_ids,
            cv=cv,
            split_meta=split_meta,
            baselines=baselines,
            economics=economics,
        )
        fitted_models[m_type] = model
        full_metrics[m_type] = metrics
        test_scores[m_type] = scores
        report_key = REPORT_KEYS[m_type]
        entry: dict[str, Any] = {
            "cv_average_precision": metrics["evaluation"]["cv_average_precision"],
            "cv_roc_auc": metrics["evaluation"]["cv_roc_auc"],
            "cv_brier_score": metrics["evaluation"]["cv_brier_score"],
            "cv_log_loss": metrics["evaluation"]["cv_log_loss"],
            "cv_ece": metrics["evaluation"]["cv_ece"],
            "oof_f1_threshold_selection": metrics["evaluation"]["oof_f1_threshold_selection"],
            "test_metrics": metrics["test"][report_key],
            "test_metrics_at_oof_f1_threshold": metrics["test"]["selected_model_at_oof_f1_threshold"],
            "top_k": metrics["test"]["top_k"],
            "model_diagnostics": metrics["model_diagnostics"],
        }
        if economics is not None:
            entry["oof_profit_threshold_selection"] = metrics["evaluation"]["oof_profit_threshold_selection"]
            entry["business_profit_at_oof_threshold"] = metrics["test"]["business_profit_at_oof_threshold"]
            entry["business_profit_at_bayes_threshold"] = metrics["test"]["business_profit_at_bayes_threshold"]
        summaries[m_type] = entry

    best_model_type = max(
        unique_types,
        key=lambda m_type: summaries[m_type]["cv_average_precision"]["mean"],
    )
    reference_model = "logistic" if "logistic" in test_scores else unique_types[0]
    bootstrap = paired_bootstrap_comparison(
        y_test,
        test_scores,
        reference_model=reference_model,
        n_bootstrap=n_bootstrap,
        random_state=RANDOM_STATE,
    )

    comparison_report: dict[str, Any] = {
        "data": {
            "input_rows": len(frame),
            "unique_customers": len(customers),
            "churn_rate": float(customers[TARGET_COLUMN].mean()),
            "missing_rates": feature_missing_rates(customers),
        },
        "evaluation": {
            **split_meta,
            "random_state": RANDOM_STATE,
            "test_fraction": TEST_SIZE,
            "train_rows": len(y_train),
            "test_rows": len(y_test),
            "train_churn_rate": float(y_train.mean()),
            "test_churn_rate": float(y_test.mean()),
            "cv_folds": CV_FOLDS,
            "selection_metric": "cv_average_precision.mean",
        },
        "best_model_type": best_model_type,
        "baselines": baselines,
        "models": summaries,
        "bootstrap": bootstrap,
    }
    return fitted_models[best_model_type], full_metrics[best_model_type], comparison_report


__all__ = [
    "BOOTSTRAP_SAMPLES",
    "CALIBRATION_CV_FOLDS",
    "CV_FOLDS",
    "ECE_BINS",
    "MODEL_TYPES",
    "RANDOM_STATE",
    "SPLIT_STRATEGIES",
    "TEST_SIZE",
    "TOP_FRACTIONS",
    "audit_scoring_batch",
    "build_model",
    "classification_metrics",
    "compare_models",
    "evaluate_profit_at_threshold",
    "expected_calibration_error",
    "format_comparison_markdown",
    "paired_bootstrap_comparison",
    "predict_churn_scores",
    "rank_customers",
    "ranking_metrics",
    "select_f1_threshold",
    "select_profit_threshold",
    "train_model",
]
