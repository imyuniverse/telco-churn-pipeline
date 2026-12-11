from pathlib import Path
from typing import BinaryIO, Sequence, TextIO

import numpy as np
import pandas as pd


DEFAULT_INPUT = Path(__file__).resolve().parent / "data" / "telecom_churn.csv"
DEFAULT_TIME_COLUMN = "signup_date"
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
FEATURE_COLUMNS = (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)
INPUT_COLUMNS = (ID_COLUMN, *FEATURE_COLUMNS)


def _contains_booleans(series: pd.Series) -> bool:
    if pd.api.types.is_bool_dtype(series):
        return True
    return series.dtype == object and bool(
        series.map(lambda value: isinstance(value, (bool, np.bool_))).any()
    )


def read_customer_csv(source: str | Path | BinaryIO | TextIO) -> pd.DataFrame:
    """Read customer CSV while keeping tokens like 'NA' intact and stripping UTF-8 BOM."""
    return pd.read_csv(
        source,
        dtype={ID_COLUMN: "string"},
        encoding="utf-8-sig",
        keep_default_na=False,
        na_values=[""],
    )


def require_columns(frame: pd.DataFrame, columns: Sequence[str]) -> None:
    """Ensure the frame has unique column names and includes every required column."""
    if frame.columns.duplicated().any():
        duplicates = list(dict.fromkeys(str(col) for col in frame.columns[frame.columns.duplicated()]))
        raise ValueError(f"Duplicate column names are not allowed: {', '.join(duplicates)}")
    missing = [name for name in columns if name not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")


def _parse_binary_target(series: pd.Series) -> pd.Series:
    if _contains_booleans(series):
        raise ValueError("churn must be 0 or 1 for every training row.")
    text = series.astype("string").str.strip()
    labels = pd.to_numeric(text, errors="coerce")
    if labels.isna().any():
        raise ValueError("churn must be 0 or 1 for every training row.")
    numeric = labels.to_numpy(dtype="float64")
    if not np.isfinite(numeric).all() or not np.isin(numeric, [0.0, 1.0]).all():
        raise ValueError("churn must be 0 or 1 for every training row.")
    return pd.Series(numeric.astype("int64"), index=series.index, name=series.name)


def _parse_timestamps(series: pd.Series, column_name: str) -> pd.Series:
    if _contains_booleans(series):
        raise ValueError(f"{column_name} must contain valid timestamps for every row.")
    if pd.api.types.is_datetime64_any_dtype(series):
        parsed = pd.to_datetime(series, errors="coerce", utc=True)
    else:
        text = series.astype("string").str.strip().replace("", pd.NA)
        parsed = pd.to_datetime(text, errors="coerce", utc=True, format="mixed")
    if parsed.isna().any():
        raise ValueError(f"{column_name} must contain valid timestamps for every row.")
    return parsed


def normalize_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply stateless, row-wise formatting and numeric validation to the 15 model features."""
    require_columns(frame, FEATURE_COLUMNS)
    features = frame.loc[:, list(FEATURE_COLUMNS)].copy()
    for name in NUMERIC_FEATURES:
        column = features[name]
        if _contains_booleans(column):
            raise ValueError(f"{name} must contain finite numbers or empty values.")
        text = column.astype("string").str.strip().replace("", pd.NA)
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


def feature_missing_rates(frame: pd.DataFrame) -> dict[str, float]:
    """Compute per-feature missing value fraction on a normalized customer frame."""
    return {name: float(frame[name].isna().mean()) for name in FEATURE_COLUMNS}


def validate_customers(
    frame: pd.DataFrame,
    *,
    training: bool = False,
    time_column: str | None = None,
) -> pd.DataFrame:
    """Validate schema, IDs, stateless feature formatting, optional timestamps, and binary targets."""
    columns: list[str] = list(INPUT_COLUMNS)
    if training:
        columns.append(TARGET_COLUMN)
    if time_column is not None:
        if not time_column.strip():
            raise ValueError("time_column must be a non-empty column name.")
        if time_column in (*INPUT_COLUMNS, TARGET_COLUMN):
            raise ValueError(f"time_column must not reuse a reserved column: {time_column}")
        columns.append(time_column)

    require_columns(frame, columns)
    if frame.empty:
        raise ValueError("The input must contain at least one customer.")

    work = frame.loc[:, columns].reset_index(drop=True)
    customer_ids = work[ID_COLUMN].astype("string").str.strip()
    if customer_ids.isna().any() or customer_ids.eq("").any():
        raise ValueError("customer_id must be present for every row.")

    customers = normalize_features(work)
    customers.insert(0, ID_COLUMN, customer_ids)
    if time_column is not None:
        customers[time_column] = _parse_timestamps(work[time_column], time_column)

    if training:
        customers[TARGET_COLUMN] = _parse_binary_target(work[TARGET_COLUMN])
        customers = customers.drop_duplicates()

    if customers[ID_COLUMN].duplicated().any():
        raise ValueError("Each customer_id must identify a single customer row.")
    return customers.reset_index(drop=True)


def clean_data(path: str | Path = DEFAULT_INPUT) -> pd.DataFrame:
    """Load, validate, and canonically format training rows without fitting dataset statistics."""
    return validate_customers(read_customer_csv(path), training=True)


if __name__ == "__main__":
    output = DEFAULT_INPUT.with_name("cleaned_churn.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    clean_data().to_csv(output, index=False)
