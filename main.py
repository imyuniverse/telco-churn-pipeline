import argparse
import hashlib
import io
import json
import pickle
import platform
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import sklearn

from data_clean import (
    DEFAULT_INPUT,
    DEFAULT_TIME_COLUMN,
    FEATURE_COLUMNS,
    ID_COLUMN,
    read_customer_csv,
    validate_customers,
)
from model_train import (
    BOOTSTRAP_SAMPLES,
    MODEL_TYPES,
    SPLIT_STRATEGIES,
    audit_scoring_batch,
    compare_models,
    format_comparison_markdown,
    predict_churn_scores,
    rank_customers,
    train_model,
)


def _validate_parent_directories(path: Path, label: str) -> None:
    for parent in path.parents:
        if parent.exists() and not parent.is_dir():
            raise ValueError(f"{label} parent is not a directory: {parent}")


def _environment_info() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }


def _load_model(model_path: Path) -> Any:
    try:
        return joblib.load(model_path)
    except (
        EOFError,
        pickle.UnpicklingError,
        KeyError,
        AttributeError,
        TypeError,
        ValueError,
        zlib.error,
        ModuleNotFoundError,
    ) as exc:
        raise ValueError(f"Could not load model artifact '{model_path}': {exc}") from exc


def _load_reference_profile(
    model_path: Path,
    reference_metrics_path: Path | None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Load training_reference from explicit metrics path or optional sibling metrics.json."""
    if reference_metrics_path is not None:
        try:
            payload = json.loads(reference_metrics_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"Could not read reference metrics '{reference_metrics_path}': {exc}"
            ) from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("training_reference"), dict):
            raise ValueError(
                f"Reference metrics '{reference_metrics_path}' does not contain a training_reference."
            )
        return payload["training_reference"], str(reference_metrics_path)

    sibling = model_path.with_name("metrics.json")
    if not sibling.is_file():
        return None, None
    try:
        payload = json.loads(sibling.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, None
    ref = payload.get("training_reference") if isinstance(payload, dict) else None
    return (ref, sibling.name) if isinstance(ref, dict) else (None, None)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "report.json"
        staged.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staged.replace(path)


def train(
    input_path: Path,
    output_dir: Path | None,
    *,
    model_type: str = "logistic",
    split_strategy: str = "stratified",
    time_column: str | None = None,
    contact_cost: float | None = None,
    retention_value: float | None = None,
) -> Path:
    """Train, evaluate, and atomically write model.joblib and metrics.json to a fresh run dir."""
    if time_column is not None and split_strategy != "temporal":
        raise ValueError("--time-column can only be set when --split-strategy temporal is used.")
    output_dir = output_dir or Path("artifacts") / f"run-{uuid4().hex[:12]}"
    if output_dir.exists() or output_dir.is_symlink():
        raise ValueError(f"Training output directory already exists: {output_dir}")
    _validate_parent_directories(output_dir, "Training output")

    csv_bytes = input_path.read_bytes()
    model, metrics = train_model(
        read_customer_csv(io.BytesIO(csv_bytes)),
        return_metrics=True,
        model_type=model_type,
        split_strategy=split_strategy,
        time_column=time_column,
        contact_cost=contact_cost,
        retention_value=retention_value,
    )
    metrics["data"]["source_file"] = input_path.name
    metrics["data"]["sha256"] = hashlib.sha256(csv_bytes).hexdigest()
    metrics["environment"] = _environment_info()

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as tmp:
        staged_run = Path(tmp) / "run"
        staged_run.mkdir()
        joblib.dump(model, staged_run / "model.joblib")
        (staged_run / "metrics.json").write_text(
            json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        staged_run.rename(output_dir)

    report_key = metrics["evaluation"]["selected_report_key"]
    report = metrics["test"][report_key]
    print(
        f"Test AP: {report['average_precision']:.4f} | ROC-AUC: {report['roc_auc']:.4f} "
        f"| ECE: {report['ece']:.4f} | Brier: {report['brier_score']:.4f}"
    )
    if "business_profit_at_oof_threshold" in metrics["test"]:
        profit = metrics["test"]["business_profit_at_oof_threshold"]
        print(
            f"Campaign net profit (OOF threshold {profit['threshold']:.3f}): "
            f"{profit['net_profit']:,.2f} | ROI: {profit['roi']:.2%}"
        )
    if not metrics["model_diagnostics"]["converged"]:
        print("Warning: solver reached max_iter without full convergence.")
    print(f"Model: {output_dir / 'model.joblib'}")
    print(f"Metrics: {output_dir / 'metrics.json'}")
    return output_dir


def compare(
    input_path: Path,
    output_dir: Path | None,
    *,
    model_types: tuple[str, ...] | list[str] = MODEL_TYPES,
    split_strategy: str = "stratified",
    time_column: str | None = None,
    contact_cost: float | None = None,
    retention_value: float | None = None,
    n_bootstrap: int = BOOTSTRAP_SAMPLES,
) -> Path:
    """Benchmark candidate models on a shared split and atomically save reports + CV winner."""
    if time_column is not None and split_strategy != "temporal":
        raise ValueError("--time-column can only be set when --split-strategy temporal is used.")
    output_dir = output_dir or Path("artifacts") / f"compare-{uuid4().hex[:12]}"
    if output_dir.exists() or output_dir.is_symlink():
        raise ValueError(f"Comparison output directory already exists: {output_dir}")
    _validate_parent_directories(output_dir, "Comparison output")

    csv_bytes = input_path.read_bytes()
    csv_sha = hashlib.sha256(csv_bytes).hexdigest()
    best_model, best_metrics, comparison = compare_models(
        read_customer_csv(io.BytesIO(csv_bytes)),
        model_types=model_types,
        split_strategy=split_strategy,
        time_column=time_column,
        contact_cost=contact_cost,
        retention_value=retention_value,
        n_bootstrap=n_bootstrap,
    )
    env = _environment_info()
    for payload in (best_metrics, comparison):
        payload["data"]["source_file"] = input_path.name
        payload["data"]["sha256"] = csv_sha
        payload["environment"] = env

    markdown_report = format_comparison_markdown(comparison)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as tmp:
        staged_run = Path(tmp) / "compare"
        staged_run.mkdir()
        joblib.dump(best_model, staged_run / "model.joblib")
        (staged_run / "metrics.json").write_text(
            json.dumps(best_metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        (staged_run / "comparison.json").write_text(
            json.dumps(comparison, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        (staged_run / "comparison.md").write_text(markdown_report, encoding="utf-8")
        staged_run.rename(output_dir)

    winner = comparison["best_model_type"]
    winner_cv = comparison["models"][winner]["cv_average_precision"]["mean"]
    winner_test = comparison["models"][winner]["test_metrics"]["average_precision"]
    print(f"Best model (by CV AP): {winner} | CV AP: {winner_cv:.4f} | Test AP: {winner_test:.4f}")
    print(f"Comparison: {output_dir / 'comparison.md'}")
    print(f"Best model artifact: {output_dir / 'model.joblib'}")
    return output_dir


def predict(
    input_path: Path,
    model_path: Path,
    output_path: Path,
    *,
    report_path: Path | None = None,
    reference_metrics_path: Path | None = None,
) -> Path:
    """Validate an unlabeled customer CSV, score with a saved model, and write ranked output."""
    if output_path.exists() and output_path.is_dir():
        raise ValueError(f"Prediction output path is an existing directory: {output_path}")
    _validate_parent_directories(output_path, "Prediction output")
    resolved_inputs = {input_path.resolve(), model_path.resolve()}
    if reference_metrics_path is not None:
        resolved_inputs.add(reference_metrics_path.resolve())
    resolved_output = output_path.resolve()
    if resolved_output in resolved_inputs:
        raise ValueError("Prediction output must differ from the input CSV and model path.")

    if report_path is not None:
        if report_path.exists() and report_path.is_dir():
            raise ValueError(f"Scoring report path is an existing directory: {report_path}")
        _validate_parent_directories(report_path, "Scoring report")
        if report_path.resolve() in (resolved_inputs | {resolved_output}):
            raise ValueError("Scoring report path must differ from input, model, and output paths.")
    elif reference_metrics_path is not None:
        raise ValueError("--reference-metrics requires --report to write drift results.")

    reference_profile: dict[str, Any] | None = None
    reference_source: str | None = None
    if report_path is not None:
        reference_profile, reference_source = _load_reference_profile(
            model_path, reference_metrics_path,
        )

    input_bytes = input_path.read_bytes()
    customers = validate_customers(read_customer_csv(io.BytesIO(input_bytes)))
    model = _load_model(model_path)
    scores = predict_churn_scores(model, customers.loc[:, list(FEATURE_COLUMNS)])
    ranked = rank_customers(customers[ID_COLUMN], scores)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_path.parent) as tmp:
        staged_csv = Path(tmp) / "predictions.csv"
        ranked.to_csv(staged_csv, index=False)
        staged_csv.replace(output_path)

    if report_path is not None:
        audit = audit_scoring_batch(
            model, customers, scores, reference_profile=reference_profile,
        )
        audit["input"] = {
            "source_file": input_path.name,
            "sha256": hashlib.sha256(input_bytes).hexdigest(),
        }
        audit["model"] = {
            "model_file": model_path.name,
            "sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        }
        if reference_source is not None:
            audit["reference_metrics_source"] = reference_source
        audit["output_file"] = output_path.name
        _write_json_atomic(report_path, audit)

    print(f"Scored {len(ranked):,} customers: {output_path}")
    if report_path is not None:
        print(f"Report: {report_path}")
    return output_path


def _add_shared_eval_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Labeled CSV.")
    parser.add_argument(
        "--split-strategy",
        choices=SPLIT_STRATEGIES,
        default="stratified",
        help="Holdout/CV split strategy (default: stratified).",
    )
    parser.add_argument(
        "--time-column",
        type=str,
        default=None,
        help=f"Timestamp column for temporal split (default: {DEFAULT_TIME_COLUMN}).",
    )
    parser.add_argument(
        "--contact-cost",
        type=float,
        default=None,
        help="Optional outreach cost per contacted customer for OOF profit thresholding.",
    )
    parser.add_argument(
        "--retention-value",
        type=float,
        default=None,
        help="Optional expected value of retaining a churner (must exceed --contact-cost).",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train, compare, or batch-score a telco churn model.")
    subcommands = parser.add_subparsers(dest="command")

    train_parser = subcommands.add_parser("train", help="Train, evaluate and save a model.")
    _add_shared_eval_args(train_parser)
    train_parser.add_argument("--output-dir", type=Path, help="New directory for model and metrics.")
    train_parser.add_argument(
        "--model-type",
        choices=MODEL_TYPES,
        default="logistic",
        help="Model family to train (default: logistic).",
    )

    compare_parser = subcommands.add_parser(
        "compare", help="Benchmark multiple models on an identical split with paired bootstrap CIs.",
    )
    _add_shared_eval_args(compare_parser)
    compare_parser.add_argument(
        "--output-dir", type=Path, help="New directory for comparison report and winning model.",
    )
    compare_parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_TYPES,
        default=list(MODEL_TYPES),
        help="Model families to compare (default: all).",
    )
    compare_parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=BOOTSTRAP_SAMPLES,
        help=f"Paired bootstrap resamples on test holdout (default: {BOOTSTRAP_SAMPLES}).",
    )

    predict_parser = subcommands.add_parser("predict", help="Rank customers from a CSV.")
    predict_parser.add_argument("--input", type=Path, required=True, help="Customer CSV.")
    predict_parser.add_argument("--model", type=Path, required=True, help="Saved model.joblib.")
    predict_parser.add_argument("--output", type=Path, required=True, help="Output predictions CSV.")
    predict_parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional JSON path for batch data quality, PSI drift, and score audit.",
    )
    predict_parser.add_argument(
        "--reference-metrics",
        type=Path,
        default=None,
        help="Optional metrics.json with training_reference (auto-detected next to model if omitted).",
    )

    args = parser.parse_args()
    try:
        if args.command == "predict":
            predict(
                args.input,
                args.model,
                args.output,
                report_path=args.report,
                reference_metrics_path=args.reference_metrics,
            )
        elif args.command == "compare":
            compare(
                args.input,
                args.output_dir,
                model_types=args.models,
                split_strategy=args.split_strategy,
                time_column=args.time_column,
                contact_cost=args.contact_cost,
                retention_value=args.retention_value,
                n_bootstrap=args.bootstrap_samples,
            )
        elif args.command == "train":
            train(
                args.input,
                args.output_dir,
                model_type=args.model_type,
                split_strategy=args.split_strategy,
                time_column=args.time_column,
                contact_cost=args.contact_cost,
                retention_value=args.retention_value,
            )
        else:
            train(DEFAULT_INPUT, None)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
