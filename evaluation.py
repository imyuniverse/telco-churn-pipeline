import math
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from data_clean import (
    CATEGORICAL_FEATURES,
    ID_COLUMN,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    feature_missing_rates,
)


ECE_BINS = 10
TOP_FRACTIONS = (0.05, 0.10, 0.20)
PSI_BINS = 10
PSI_EPSILON = 1e-6
PSI_MODERATE_THRESHOLD = 0.10
PSI_SIGNIFICANT_THRESHOLD = 0.25
MISSING_DELTA_ALERT_THRESHOLD = 0.05
BOOTSTRAP_SAMPLES = 200


def expected_calibration_error(
    y_true: Sequence[int] | pd.Series | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    *,
    n_bins: int = ECE_BINS,
) -> float:
    """Compute equal-width Expected Calibration Error (ECE) on probabilities in [0, 1]."""
    if n_bins < 1:
        raise ValueError("n_bins must be a positive integer.")
    labels = np.asarray(y_true, dtype="float64")
    probs = np.asarray(scores, dtype="float64")
    if len(labels) == 0 or len(labels) != len(probs):
        raise ValueError("y_true and scores must be non-empty sequences of equal length.")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = len(labels)
    for idx in range(n_bins):
        low, high = edges[idx], edges[idx + 1]
        mask = (probs >= low) & (probs <= high) if idx == 0 else (probs > low) & (probs <= high)
        count = int(mask.sum())
        if count > 0:
            ece += (count / total) * abs(float(labels[mask].mean()) - float(probs[mask].mean()))
    return float(ece)


def select_f1_threshold(
    y_true: Sequence[int] | pd.Series | np.ndarray,
    scores: Sequence[float] | np.ndarray,
) -> dict[str, float]:
    """Select the operating threshold maximizing F1 on out-of-fold training predictions."""
    labels = np.asarray(y_true, dtype="int64")
    probs = np.asarray(scores, dtype="float64")
    precisions, recalls, thresholds = precision_recall_curve(labels, probs)
    if len(thresholds) == 0:
        return {"threshold": 0.5, "oof_f1": 0.0, "oof_precision": 0.0, "oof_recall": 0.0}
    p = precisions[:-1]
    r = recalls[:-1]
    denom = p + r
    f1_values = np.divide(2.0 * p * r, denom, out=np.zeros_like(denom), where=denom > 0.0)
    best_idx = int(np.argmax(f1_values))
    return {
        "threshold": float(thresholds[best_idx]),
        "oof_f1": float(f1_values[best_idx]),
        "oof_precision": float(p[best_idx]),
        "oof_recall": float(r[best_idx]),
    }


def validate_business_economics(
    contact_cost: float | None,
    retention_value: float | None,
) -> tuple[float, float] | None:
    """Validate optional campaign economics (contact_cost and retention_value)."""
    if contact_cost is None and retention_value is None:
        return None
    if contact_cost is None or retention_value is None:
        raise ValueError("Both contact_cost and retention_value must be provided together.")
    cost = float(contact_cost)
    value = float(retention_value)
    if not (math.isfinite(cost) and math.isfinite(value)):
        raise ValueError("contact_cost and retention_value must be finite numbers.")
    if cost <= 0.0:
        raise ValueError("contact_cost must be strictly positive.")
    if value <= cost:
        raise ValueError("retention_value must be strictly greater than contact_cost.")
    return cost, value


def evaluate_profit_at_threshold(
    y_true: Sequence[int] | pd.Series | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    *,
    threshold: float,
    contact_cost: float,
    retention_value: float,
) -> dict[str, float | int]:
    """Evaluate campaign net profit and ROI for contacting customers with score >= threshold."""
    labels = np.asarray(y_true, dtype="int64")
    probs = np.asarray(scores, dtype="float64")
    contacted = probs >= threshold
    n_contacted = int(contacted.sum())
    true_positives = int((contacted & (labels == 1)).sum())
    total_cost = float(n_contacted * contact_cost)
    gross_value = float(true_positives * retention_value)
    net_profit = gross_value - total_cost
    roi = float(net_profit / total_cost) if total_cost > 0.0 else 0.0
    return {
        "threshold": float(threshold),
        "contacted_customers": n_contacted,
        "contact_rate": float(n_contacted / len(labels)) if len(labels) else 0.0,
        "saved_churners": true_positives,
        "total_cost": total_cost,
        "gross_value": gross_value,
        "net_profit": float(net_profit),
        "profit_per_customer": float(net_profit / len(labels)) if len(labels) else 0.0,
        "roi": roi,
    }


def select_profit_threshold(
    y_true: Sequence[int] | pd.Series | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    *,
    contact_cost: float,
    retention_value: float,
) -> dict[str, float | int]:
    """Select the operating threshold maximizing net retention profit on OOF predictions."""
    cost, value = validate_business_economics(contact_cost, retention_value) or (0.0, 0.0)
    labels = np.asarray(y_true, dtype="int64")
    probs = np.asarray(scores, dtype="float64")
    order = np.argsort(-probs, kind="mergesort")
    sorted_probs = probs[order]
    sorted_labels = labels[order]

    # Only inspect threshold boundaries where the score strictly changes (avoid splitting ties)
    change_indices = np.flatnonzero(np.diff(sorted_probs) < 0)
    candidate_ends = np.append(change_indices + 1, len(sorted_probs))

    cum_tp = np.cumsum(sorted_labels)
    best_profit = 0.0
    best_threshold = float(sorted_probs[0] + 1e-12) if len(sorted_probs) else 1.0
    for end in candidate_ends:
        tp = int(cum_tp[end - 1])
        profit = tp * value - int(end) * cost
        if profit > best_profit:
            best_profit = float(profit)
            best_threshold = float(sorted_probs[end - 1])

    summary = evaluate_profit_at_threshold(
        labels, probs, threshold=best_threshold, contact_cost=cost, retention_value=value,
    )
    return {
        "contact_cost": cost,
        "retention_value": value,
        "bayes_calibrated_threshold": float(cost / value),
        "threshold": float(best_threshold),
        "oof_net_profit": float(summary["net_profit"]),
        "oof_contact_rate": float(summary["contact_rate"]),
        "oof_roi": float(summary["roi"]),
    }


def rank_customers(
    customer_ids: Sequence[str] | pd.Series,
    scores: Sequence[float] | np.ndarray,
) -> pd.DataFrame:
    """Rank customers by descending churn_score, breaking ties deterministically by customer_id."""
    ids = pd.Series(customer_ids, dtype="string").reset_index(drop=True)
    score_array = np.asarray(scores, dtype="float64")
    if score_array.ndim != 1 or len(ids) != len(score_array):
        raise ValueError("customer_ids and scores must be 1D sequences of equal length.")
    if not np.isfinite(score_array).all():
        raise ValueError("scores must contain only finite numbers.")
    ranked = pd.DataFrame({ID_COLUMN: ids, "churn_score": score_array})
    ranked = ranked.sort_values(
        ["churn_score", ID_COLUMN], ascending=[False, True], kind="mergesort",
    ).reset_index(drop=True)
    ranked["rank"] = np.arange(1, len(ranked) + 1, dtype="int64")
    return ranked


def classification_metrics(
    y_true: Sequence[int] | pd.Series | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
) -> dict[str, Any]:
    """Compute thresholded, ranking, calibration, and proper-scoring metrics."""
    score_array = np.asarray(scores, dtype="float64")
    return {
        "accuracy": float(accuracy_score(y_true, labels)),
        "roc_auc": float(roc_auc_score(y_true, score_array)),
        "average_precision": float(average_precision_score(y_true, score_array)),
        "brier_score": float(brier_score_loss(y_true, score_array)),
        "log_loss": float(log_loss(y_true, score_array, labels=[0, 1])),
        "ece": expected_calibration_error(y_true, score_array),
        "mean_predicted_score": float(np.mean(score_array)),
        "recall": float(recall_score(y_true, labels, zero_division=0)),
        "precision": float(precision_score(y_true, labels, zero_division=0)),
        "f1": float(f1_score(y_true, labels, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, labels, labels=[0, 1]).tolist(),
    }


def ranking_metrics(
    customer_ids: Sequence[str] | pd.Series,
    y_true: Sequence[int] | pd.Series | np.ndarray,
    scores: Sequence[float] | np.ndarray,
) -> list[dict[str, float | int]]:
    """Compute top-K precision, recall, and lift aligned positionally across inputs."""
    ids = pd.Series(customer_ids, dtype="string").reset_index(drop=True)
    labels = pd.Series(np.asarray(y_true, dtype="int64"))
    score_array = np.asarray(scores, dtype="float64")
    if score_array.ndim != 1 or not (len(ids) == len(labels) == len(score_array)):
        raise ValueError("customer_ids, y_true, and scores must be 1D sequences of equal length.")
    if len(labels) == 0:
        raise ValueError("Ranking metrics require at least one customer.")
    if not np.isfinite(score_array).all():
        raise ValueError("scores must contain only finite numbers.")

    positives = int(labels.sum())
    if positives <= 0:
        raise ValueError("Ranking metrics require at least one positive label.")

    table = pd.DataFrame({
        ID_COLUMN: ids,
        "churn_score": score_array,
        TARGET_COLUMN: labels,
    }).sort_values(["churn_score", ID_COLUMN], ascending=[False, True], kind="mergesort")
    ordered_labels = table[TARGET_COLUMN].to_numpy()
    prevalence = positives / len(ordered_labels)

    results = []
    for fraction in TOP_FRACTIONS:
        count = min(len(ordered_labels), math.ceil(len(ordered_labels) * fraction))
        hits = int(ordered_labels[:count].sum())
        precision = hits / count
        results.append({
            "fraction": float(fraction),
            "customers": int(count),
            "true_positives": hits,
            "precision": float(precision),
            "recall": float(hits / positives),
            "lift": float(precision / prevalence),
        })
    return results


def paired_bootstrap_comparison(
    y_true: Sequence[int] | pd.Series | np.ndarray,
    model_scores: dict[str, Sequence[float] | np.ndarray],
    *,
    reference_model: str | None = None,
    n_bootstrap: int = BOOTSTRAP_SAMPLES,
    random_state: int = 42,
) -> dict[str, Any]:
    """Estimate 95% bootstrap CIs and paired deltas against a reference model on holdout data."""
    if n_bootstrap < 10:
        raise ValueError("n_bootstrap must be at least 10.")
    labels = np.asarray(y_true, dtype="int64")
    if len(labels) < 2 or len(np.unique(labels)) != 2:
        raise ValueError("Bootstrap comparison requires both classes in y_true.")
    if not model_scores:
        raise ValueError("model_scores must contain at least one model.")

    arrays = {name: np.asarray(scores, dtype="float64") for name, scores in model_scores.items()}
    for name, arr in arrays.items():
        if arr.ndim != 1 or len(arr) != len(labels):
            raise ValueError(f"Scores for '{name}' must match y_true length.")

    ref_name = reference_model if reference_model in arrays else next(iter(arrays))
    rng = np.random.default_rng(random_state)
    n = len(labels)
    ap_samples: dict[str, list[float]] = {name: [] for name in arrays}
    roc_samples: dict[str, list[float]] = {name: [] for name in arrays}
    brier_samples: dict[str, list[float]] = {name: [] for name in arrays}

    # Draw paired resamples so all models share identical test subsets per replicate
    attempts = 0
    max_attempts = n_bootstrap * 5
    while len(ap_samples[ref_name]) < n_bootstrap and attempts < max_attempts:
        attempts += 1
        idx = rng.integers(0, n, size=n)
        y_b = labels[idx]
        if y_b.min() == y_b.max():
            continue
        for name, scores in arrays.items():
            s_b = scores[idx]
            ap_samples[name].append(float(average_precision_score(y_b, s_b)))
            roc_samples[name].append(float(roc_auc_score(y_b, s_b)))
            brier_samples[name].append(float(brier_score_loss(y_b, s_b)))

    completed = len(ap_samples[ref_name])
    if completed < 10:
        raise ValueError("Too few valid two-class bootstrap resamples could be drawn.")

    def _ci_summary(values: list[float]) -> dict[str, float]:
        arr = np.asarray(values, dtype="float64")
        low, high = np.quantile(arr, [0.025, 0.975])
        return {
            "mean": float(arr.mean()),
            "ci95_low": float(low),
            "ci95_high": float(high),
        }

    ref_ap = np.asarray(ap_samples[ref_name], dtype="float64")
    ref_brier = np.asarray(brier_samples[ref_name], dtype="float64")
    per_model: dict[str, Any] = {}
    for name in arrays:
        entry: dict[str, Any] = {
            "average_precision": _ci_summary(ap_samples[name]),
            "roc_auc": _ci_summary(roc_samples[name]),
            "brier_score": _ci_summary(brier_samples[name]),
        }
        if name != ref_name:
            delta_ap = np.asarray(ap_samples[name], dtype="float64") - ref_ap
            delta_brier = np.asarray(brier_samples[name], dtype="float64") - ref_brier
            ap_low, ap_high = np.quantile(delta_ap, [0.025, 0.975])
            brier_low, brier_high = np.quantile(delta_brier, [0.025, 0.975])
            p_pos = float(np.mean(delta_ap >= 0.0))
            p_neg = float(np.mean(delta_ap <= 0.0))
            entry["paired_vs_reference"] = {
                "reference_model": ref_name,
                "delta_ap_mean": float(delta_ap.mean()),
                "delta_ap_ci95_low": float(ap_low),
                "delta_ap_ci95_high": float(ap_high),
                "prob_ap_better": float(np.mean(delta_ap > 0.0)),
                "two_sided_ap_p_value": float(min(1.0, 2.0 * min(p_pos, p_neg))),
                "delta_brier_mean": float(delta_brier.mean()),
                "delta_brier_ci95_low": float(brier_low),
                "delta_brier_ci95_high": float(brier_high),
            }
        per_model[name] = entry

    return {
        "n_bootstrap": completed,
        "reference_model": ref_name,
        "models": per_model,
    }


def _psi_from_proportions(expected: Sequence[float], actual: Sequence[float]) -> float:
    exp_arr = np.clip(np.asarray(expected, dtype="float64"), PSI_EPSILON, None)
    act_arr = np.clip(np.asarray(actual, dtype="float64"), PSI_EPSILON, None)
    exp_arr = exp_arr / exp_arr.sum()
    act_arr = act_arr / act_arr.sum()
    return float(np.sum((act_arr - exp_arr) * np.log(act_arr / exp_arr)))


def _psi_status(psi: float) -> str:
    if psi >= PSI_SIGNIFICANT_THRESHOLD:
        return "significant"
    if psi >= PSI_MODERATE_THRESHOLD:
        return "moderate"
    return "stable"


def _numeric_histogram_profile(values: np.ndarray, *, n_bins: int = PSI_BINS) -> dict[str, Any]:
    finite = values[np.isfinite(values)]
    missing_rate = float(1.0 - len(finite) / len(values)) if len(values) else 0.0
    if len(finite) == 0:
        return {"interior_edges": [], "proportions": [], "missing_rate": missing_rate}

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    raw_edges = np.quantile(finite, quantiles)
    # Deduplicate interior edges when values have ties or are constant
    interior = np.unique(raw_edges[1:-1])
    edges = [-math.inf, *[float(e) for e in interior], math.inf]
    counts, _ = np.histogram(finite, bins=edges)
    proportions = (counts / len(finite)).tolist()
    return {
        "interior_edges": [float(e) for e in interior],
        "proportions": [float(p) for p in proportions],
        "missing_rate": missing_rate,
    }


def _numeric_psi(values: np.ndarray, profile: dict[str, Any]) -> float:
    expected = profile.get("proportions", [])
    if not expected:
        return 0.0
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return 0.0
    interior = profile.get("interior_edges", [])
    edges = [-math.inf, *interior, math.inf]
    counts, _ = np.histogram(finite, bins=edges)
    actual = counts / len(finite)
    return _psi_from_proportions(expected, actual)


def build_training_reference(
    X_train: pd.DataFrame,
    oof_scores: Sequence[float] | np.ndarray,
) -> dict[str, Any]:
    """Build a PII-free training distribution reference for PSI feature and score drift checks."""
    numeric_profiles: dict[str, Any] = {}
    for name in NUMERIC_FEATURES:
        arr = X_train[name].to_numpy(dtype="float64")
        numeric_profiles[name] = _numeric_histogram_profile(arr)

    categorical_profiles: dict[str, dict[str, Any]] = {}
    for name in CATEGORICAL_FEATURES:
        series = X_train[name]
        missing_rate = float(series.isna().mean()) if len(series) else 0.0
        non_null = series.dropna().astype(str)
        counts = non_null.value_counts() / len(series) if len(series) else pd.Series(dtype="float64")
        categorical_profiles[name] = {
            "missing_rate": missing_rate,
            "categories": {str(k): float(v) for k, v in counts.items()},
        }

    score_arr = np.asarray(oof_scores, dtype="float64")
    return {
        "train_rows": int(len(X_train)),
        "missing_rates": feature_missing_rates(X_train),
        "numeric": numeric_profiles,
        "categorical": categorical_profiles,
        "oof_score_distribution": _numeric_histogram_profile(score_arr),
    }


def compute_drift_against_reference(
    customers: pd.DataFrame,
    scores: Sequence[float] | np.ndarray,
    reference: dict[str, Any],
) -> dict[str, Any]:
    """Compute numeric/categorical/score PSI and missing-rate deltas against a training reference."""
    feature_psi: dict[str, dict[str, Any]] = {}
    alerts: list[dict[str, Any]] = []

    for name, profile in reference.get("numeric", {}).items():
        if name not in customers.columns:
            continue
        psi = _numeric_psi(customers[name].to_numpy(dtype="float64"), profile)
        status = _psi_status(psi)
        feature_psi[name] = {"psi": psi, "status": status}
        if status == "significant":
            alerts.append({"feature": name, "type": "feature_psi", "value": psi})

    for name, expected_profile in reference.get("categorical", {}).items():
        if name not in customers.columns:
            continue
        series = customers[name]
        expected_cats = expected_profile.get("categories", {})
        expected_missing = float(expected_profile.get("missing_rate", 0.0))
        actual_missing = float(series.isna().mean()) if len(series) else 0.0
        non_null = series.dropna().astype(str)
        actual_cats = (
            (non_null.value_counts() / len(series)).to_dict() if len(series) else {}
        )
        all_keys = sorted(set(expected_cats) | set(actual_cats))
        exp_vec = [float(expected_cats.get(k, 0.0)) for k in all_keys]
        act_vec = [float(actual_cats.get(k, 0.0)) for k in all_keys]
        if expected_missing > 0.0 or actual_missing > 0.0:
            exp_vec.append(expected_missing)
            act_vec.append(actual_missing)
        psi = _psi_from_proportions(exp_vec, act_vec)
        status = _psi_status(psi)
        feature_psi[name] = {"psi": psi, "status": status}
        if status == "significant":
            alerts.append({"feature": name, "type": "feature_psi", "value": psi})

    score_profile = reference.get("oof_score_distribution", {})
    score_psi = _numeric_psi(np.asarray(scores, dtype="float64"), score_profile)
    score_status = _psi_status(score_psi)
    if score_status == "significant":
        alerts.append({"feature": "churn_score", "type": "score_psi", "value": score_psi})

    batch_missing = feature_missing_rates(customers)
    train_missing = reference.get("missing_rates", {})
    missing_deltas: dict[str, float] = {}
    for name, rate in batch_missing.items():
        delta = float(rate - float(train_missing.get(name, 0.0)))
        missing_deltas[name] = delta
        if abs(delta) >= MISSING_DELTA_ALERT_THRESHOLD:
            alerts.append({"feature": name, "type": "missing_rate_shift", "value": delta})

    return {
        "score_psi": {"psi": score_psi, "status": score_status},
        "feature_psi": feature_psi,
        "missing_rate_deltas": missing_deltas,
        "alerts": alerts,
    }


def format_comparison_markdown(comparison: dict[str, Any]) -> str:
    """Render a clean Markdown benchmark report from compare_models() output."""
    eval_meta = comparison["evaluation"]
    bootstrap = comparison["bootstrap"]
    lines = [
        "# Model Comparison Report",
        "",
        f"- **Split strategy**: `{eval_meta['split_strategy']}` (`{eval_meta['cv_strategy']}`)",
        f"- **Rows**: {eval_meta['train_rows']:,} train / {eval_meta['test_rows']:,} test "
        f"(test churn rate: **{eval_meta['test_churn_rate']:.2%}**)",
        f"- **Winner selected by CV AP (no test leakage)**: `{comparison['best_model_type']}`",
        f"- **Bootstrap resamples**: {bootstrap['n_bootstrap']} (paired vs `{bootstrap['reference_model']}`)",
        "",
        "| Model | CV AP (mean ± std) | Test AP (95% CI) | Test ROC-AUC (95% CI) | Brier | ECE | Top-10% Lift | ΔAP vs ref (p) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for base_key, label in (
        ("dummy_most_frequent", "Dummy (most frequent)"),
        ("dummy_prior", "Dummy (prior)"),
    ):
        rep = comparison["baselines"][base_key]
        lines.append(
            f"| {label} | — | {rep['average_precision']:.4f} | {rep['roc_auc']:.4f} "
            f"| {rep['brier_score']:.4f} | {rep['ece']:.4f} | — | — |"
        )

    for model_type, entry in comparison["models"].items():
        cv_ap = entry["cv_average_precision"]
        test_rep = entry["test_metrics"]
        boot = bootstrap["models"][model_type]
        ap_ci = boot["average_precision"]
        roc_ci = boot["roc_auc"]
        top10 = next((row for row in entry["top_k"] if math.isclose(row["fraction"], 0.10)), None)
        lift_str = f"{top10['lift']:.2f}×" if top10 is not None else "—"
        if "paired_vs_reference" in boot:
            delta = boot["paired_vs_reference"]
            delta_str = f"{delta['delta_ap_mean']:+.4f} (p={delta['two_sided_ap_p_value']:.3f})"
        else:
            delta_str = "ref"
        name_cell = (
            f"**`{model_type}`**"
            if model_type == comparison["best_model_type"]
            else f"`{model_type}`"
        )
        lines.append(
            f"| {name_cell} "
            f"| {cv_ap['mean']:.4f} ± {cv_ap['std']:.4f} "
            f"| {test_rep['average_precision']:.4f} [{ap_ci['ci95_low']:.4f}, {ap_ci['ci95_high']:.4f}] "
            f"| {test_rep['roc_auc']:.4f} [{roc_ci['ci95_low']:.4f}, {roc_ci['ci95_high']:.4f}] "
            f"| {test_rep['brier_score']:.4f} | {test_rep['ece']:.4f} | {lift_str} | {delta_str} |"
        )

    return "\n".join(lines) + "\n"
