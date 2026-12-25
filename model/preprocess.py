"""Shared stateless data cleaning and feature engineering for Telco Customer Churn.

This module is intentionally used identically by both the training notebook
(`notebooks/churn_experiment.ipynb`) and production inference (`model/predict.py`)
to guarantee zero train/serve skew.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Raw 19 input features required at inference time (excludes customerID and Churn).
REQUIRED_COLUMNS: list[str] = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

SERVICE_COLUMNS: list[str] = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

AUTO_PAY_METHODS: set[str] = {
    "Bank transfer (automatic)",
    "Credit card (automatic)",
}

NUMERIC_FEATURES: list[str] = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "avg_monthly_spend",
    "num_services",
    "is_auto_pay",
]

CATEGORICAL_FEATURES: list[str] = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "tenure_group",
]


def _strip_strings(series: pd.Series) -> pd.Series:
    """Strip leading/trailing whitespace from string values without altering NaNs."""
    return series.map(lambda v: v.strip() if isinstance(v, str) else v)


def _bucket_tenure(tenure: pd.Series) -> pd.Series:
    """Bucket tenure (months) into ordered string groups, mapping 0 into '0-12'."""
    bins = [-np.inf, 12, 24, 48, np.inf]
    labels = ["0-12", "13-24", "25-48", "49+"]
    bucketed = pd.cut(tenure, bins=bins, labels=labels, right=True)
    return bucketed.astype("object")


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw Telco customer records and engineer model-ready features.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame containing at least ``REQUIRED_COLUMNS``. Optional
        identifier/target columns (``customerID``, ``Churn``) are safely dropped.

    Returns
    -------
    pd.DataFrame
        Statelessly transformed feature DataFrame containing
        ``NUMERIC_FEATURES + CATEGORICAL_FEATURES`` in canonical order.

    Raises
    ------
    TypeError
        If ``df`` is not a pandas DataFrame.
    ValueError
        If any required column is missing from ``df``.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")

    out = df.copy()

    # Drop identifier and target columns if present.
    cols_to_drop = [c for c in ("customerID", "Churn") if c in out.columns]
    if cols_to_drop:
        out = out.drop(columns=cols_to_drop)

    # Validate required schema.
    missing = [col for col in REQUIRED_COLUMNS if col not in out.columns]
    if missing:
        raise ValueError(
            f"Missing required input column(s): {', '.join(missing)}"
        )

    # Keep only required columns and normalize string whitespace safely.
    out = out[REQUIRED_COLUMNS].copy()

    raw_numeric_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
    for col in REQUIRED_COLUMNS:
        if col not in raw_numeric_cols:
            out[col] = _strip_strings(out[col])
            out[col] = out[col].replace({"": np.nan})

    # Coerce numeric columns (turns blank ' ' TotalCharges strings into NaN).
    for col in raw_numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    # Fill missing TotalCharges with MonthlyCharges * max(tenure, 1).
    safe_tenure = out["tenure"].fillna(0).clip(lower=1)
    estimated_total = out["MonthlyCharges"] * safe_tenure
    out["TotalCharges"] = out["TotalCharges"].fillna(estimated_total)

    # Feature engineering.
    out["avg_monthly_spend"] = out["TotalCharges"] / safe_tenure
    out["num_services"] = (
        out[SERVICE_COLUMNS].eq("Yes").sum(axis=1).astype(int)
    )
    out["is_auto_pay"] = (
        out["PaymentMethod"].isin(AUTO_PAY_METHODS).astype(int)
    )
    out["tenure_group"] = _bucket_tenure(out["tenure"])

    return out[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
