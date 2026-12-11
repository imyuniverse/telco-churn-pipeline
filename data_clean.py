from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_INPUT = Path(__file__).resolve().parent / "data" / "telecom_churn.csv"
ID_COLUMN = "customer_id"
TARGET_COLUMN = "churn"
NUMERIC_FEATURES = (
    "age",
    "tenure_months",
    "num_devices",
    "monthly_charges",
    "discount_pct",
    "is_autopay",
    "avg_session_minutes",
    "sessions_last_30d",
    "last_login_days_ago",
    "support_tickets_90d",
    "payment_failures_12m",
    "satisfaction_score",
    "total_charges",
)
CATEGORICAL_FEATURES = ("region", "plan")
INPUT_COLUMNS = (ID_COLUMN, *NUMERIC_FEATURES, *CATEGORICAL_FEATURES)


def read_customer_csv(source):
    return pd.read_csv(
        source,
        dtype={ID_COLUMN: "string"},
        keep_default_na=False,
        na_values=[""],
    )


def require_columns(frame, columns):
    missing = [name for name in columns if name not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")


def validate_customers(frame, *, training=False):
    columns = (*INPUT_COLUMNS, TARGET_COLUMN) if training else INPUT_COLUMNS
    require_columns(frame, columns)
    if frame.empty:
        raise ValueError("The input must contain at least one customer.")

    customers = frame.loc[:, list(columns)].copy()
    customers[ID_COLUMN] = customers[ID_COLUMN].astype("string").str.strip()
    if customers[ID_COLUMN].isna().any() or customers[ID_COLUMN].eq("").any():
        raise ValueError("customer_id must be present for every row.")

    if training:
        labels = pd.to_numeric(customers[TARGET_COLUMN], errors="coerce")
        if not labels.isin([0, 1]).all():
            raise ValueError("churn must be 0 or 1 for every training row.")
        customers[TARGET_COLUMN] = labels.astype("int64")
        customers = customers.drop_duplicates()

    if customers[ID_COLUMN].duplicated().any():
        raise ValueError("Each customer_id must identify a single customer row.")
    return customers.reset_index(drop=True)


def normalize_features(frame):
    """Apply fixed formatting rules without learning anything from the input."""
    features = frame.copy()
    for name in NUMERIC_FEATURES:
        text = features[name].astype("string").str.strip().replace("", pd.NA)
        numeric = pd.to_numeric(text, errors="coerce").astype("float64")
        malformed = text.notna() & ~np.isfinite(numeric)
        if malformed.any():
            raise ValueError(f"{name} must contain finite numbers or empty values.")
        features[name] = numeric

    for name in CATEGORICAL_FEATURES:
        category = features[name].astype("string").str.strip().str.casefold()
        category = category.replace("", pd.NA)
        features[name] = category.astype(object).where(category.notna(), np.nan)

    return features


def clean_data(path=DEFAULT_INPUT):
    """Load and validate training rows without fitting preprocessing statistics."""
    return validate_customers(read_customer_csv(path), training=True)


if __name__ == "__main__":
    clean_data().to_csv(DEFAULT_INPUT.with_name("cleaned_churn.csv"), index=False)
