import math

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from data_clean import (
    CATEGORICAL_FEATURES,
    ID_COLUMN,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    normalize_features,
    validate_customers,
)


RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
TOP_FRACTIONS = (0.05, 0.10, 0.20)


def build_model():
    numeric = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        StandardScaler(),
    )
    categorical = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="__missing__"),
        OneHotEncoder(handle_unknown="ignore"),
    )
    preprocessing = ColumnTransformer([
        ("numeric", numeric, list(NUMERIC_FEATURES)),
        ("categorical", categorical, list(CATEGORICAL_FEATURES)),
    ])
    return make_pipeline(
        FunctionTransformer(normalize_features),
        preprocessing,
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE),
    )


def rank_customers(customer_ids, scores):
    ranked = pd.DataFrame({ID_COLUMN: customer_ids, "churn_score": scores})
    ranked = ranked.sort_values(["churn_score", ID_COLUMN], ascending=[False, True])
    ranked["rank"] = np.arange(1, len(ranked) + 1)
    return ranked


def classification_metrics(y_true, labels, scores):
    return {
        "accuracy": accuracy_score(y_true, labels),
        "roc_auc": roc_auc_score(y_true, scores),
        "average_precision": average_precision_score(y_true, scores),
        "recall": recall_score(y_true, labels, zero_division=0),
        "precision": precision_score(y_true, labels, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, labels, labels=[0, 1]).tolist(),
    }


def ranking_metrics(customer_ids, y_true, scores):
    ranked = rank_customers(customer_ids, scores)
    labels = y_true.loc[ranked.index]
    positives = int(labels.sum())
    prevalence = positives / len(labels)
    results = []
    for fraction in TOP_FRACTIONS:
        count = math.ceil(len(labels) * fraction)
        hits = int(labels.iloc[:count].sum())
        results.append({
            "fraction": fraction,
            "customers": count,
            "true_positives": hits,
            "precision": hits / count,
            "recall": hits / positives,
            "lift": (hits / count) / prevalence,
        })
    return results


def train_model(frame, *, return_metrics=False):
    customers = validate_customers(frame, training=True)
    X = customers.drop(columns=TARGET_COLUMN)
    y = customers[TARGET_COLUMN]
    if y.nunique() != 2 or y.value_counts().min() <= CV_FOLDS:
        raise ValueError("Training requires at least six distinct customers of each class.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y,
    )
    if y_train.value_counts().min() < CV_FOLDS or y_test.nunique() != 2:
        raise ValueError("Both classes must support five training folds and a stratified test set.")

    model = build_model()
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(
        model, X_train, y_train, cv=cv, scoring="average_precision", error_score="raise",
    )
    model.fit(X_train, y_train)
    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    scores = model.predict_proba(X_test)[:, 1]
    metrics = {
        "data": {
            "input_rows": len(frame),
            "unique_customers": len(customers),
            "churn_rate": float(y.mean()),
        },
        "evaluation": {
            "random_state": RANDOM_STATE,
            "test_fraction": TEST_SIZE,
            "train_rows": len(y_train),
            "test_rows": len(y_test),
            "test_churn_rate": float(y_test.mean()),
            "decision_threshold": 0.5,
            "cv_folds": CV_FOLDS,
            "cv_average_precision": {
                "fold_scores": cv_scores.tolist(),
                "mean": float(cv_scores.mean()),
                "std": float(cv_scores.std()),
            },
        },
        "test": {
            "dummy_most_frequent": classification_metrics(
                y_test, baseline.predict(X_test), baseline.predict_proba(X_test)[:, 1],
            ),
            "balanced_logistic_regression": classification_metrics(
                y_test, model.predict(X_test), scores,
            ),
            "top_k": ranking_metrics(X_test[ID_COLUMN], y_test, scores),
        },
    }
    return (model, metrics) if return_metrics else model
