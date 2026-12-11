import argparse
import hashlib
import io
import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import sklearn

from data_clean import DEFAULT_INPUT, ID_COLUMN, read_customer_csv, validate_customers
from model_train import rank_customers, train_model


def train(input_path, output_dir):
    output_dir = output_dir or Path("artifacts") / f"run-{uuid4().hex[:12]}"
    if output_dir.exists() or output_dir.is_symlink():
        raise ValueError(f"Training output directory already exists: {output_dir}")

    csv_bytes = input_path.read_bytes()
    model, metrics = train_model(read_customer_csv(io.BytesIO(csv_bytes)), return_metrics=True)
    metrics["data"]["source_file"] = input_path.name
    metrics["data"]["sha256"] = hashlib.sha256(csv_bytes).hexdigest()
    metrics["environment"] = {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as tmp:
        staged_run = Path(tmp) / "run"
        staged_run.mkdir()
        joblib.dump(model, staged_run / "model.joblib")
        (staged_run / "metrics.json").write_text(
            json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        staged_run.rename(output_dir)

    report = metrics["test"]["balanced_logistic_regression"]
    print(f"Test AP: {report['average_precision']:.4f} | ROC-AUC: {report['roc_auc']:.4f}")
    print(f"Model: {output_dir / 'model.joblib'}")
    print(f"Metrics: {output_dir / 'metrics.json'}")


def predict(input_path, model_path, output_path):
    if output_path.resolve() in {input_path.resolve(), model_path.resolve()}:
        raise ValueError("Prediction output must differ from the input CSV and model path.")

    customers = validate_customers(read_customer_csv(input_path))
    model = joblib.load(model_path)
    scores = model.predict_proba(customers)[:, 1]
    ranked = rank_customers(customers[ID_COLUMN], scores)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_path.parent) as tmp:
        staged_csv = Path(tmp) / "predictions.csv"
        ranked.to_csv(staged_csv, index=False)
        staged_csv.replace(output_path)
    print(f"Scored {len(ranked):,} customers: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Train or batch-score a telco churn model.")
    subcommands = parser.add_subparsers(dest="command")

    train_parser = subcommands.add_parser("train", help="Train, evaluate and save a model.")
    train_parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Labeled CSV.")
    train_parser.add_argument("--output-dir", type=Path, help="New directory for model and metrics.")

    predict_parser = subcommands.add_parser("predict", help="Rank customers from a CSV.")
    predict_parser.add_argument("--input", type=Path, required=True, help="Customer CSV.")
    predict_parser.add_argument("--model", type=Path, required=True, help="Saved model.joblib.")
    predict_parser.add_argument("--output", type=Path, required=True, help="Output predictions CSV.")

    args = parser.parse_args()
    try:
        if args.command == "predict":
            predict(args.input, args.model, args.output)
        elif args.command == "train":
            train(args.input, args.output_dir)
        else:
            train(DEFAULT_INPUT, None)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
