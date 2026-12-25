"""Artifact loading, batch/single inference, and local prediction explanations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from model.preprocess import REQUIRED_COLUMNS, prepare_features

MODEL_DIR = Path(__file__).resolve().parent
PIPELINE_PATH = MODEL_DIR / "churn_pipeline.pkl"
METADATA_PATH = MODEL_DIR / "metadata.json"

_pipeline: Any | None = None
_metadata: dict[str, Any] | None = None

# Neutral/reference fallback values used only if metadata lacks feature_baselines.
_DEFAULT_BASELINES: dict[str, Any] = {
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 29.0,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "One year",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Mailed check",
    "MonthlyCharges": 70.35,
    "TotalCharges": 1397.5,
}

_PRETTY_NAMES: dict[str, str] = {
    "gender": "Gender",
    "SeniorCitizen": "Senior Citizen",
    "Partner": "Has Partner",
    "Dependents": "Has Dependents",
    "tenure": "Tenure (months)",
    "PhoneService": "Phone Service",
    "MultipleLines": "Multiple Lines",
    "InternetService": "Internet Service",
    "OnlineSecurity": "Online Security",
    "OnlineBackup": "Online Backup",
    "DeviceProtection": "Device Protection",
    "TechSupport": "Tech Support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming Movies",
    "Contract": "Contract Type",
    "PaperlessBilling": "Paperless Billing",
    "PaymentMethod": "Payment Method",
    "MonthlyCharges": "Monthly Charges ($)",
    "TotalCharges": "Total Charges ($)",
    "avg_monthly_spend": "Avg Monthly Spend ($)",
    "num_services": "Add-on Services Count",
    "is_auto_pay": "Automatic Payment",
    "tenure_group": "Tenure Group",
}


def load_artifacts(force_reload: bool = False) -> tuple[Any, dict[str, Any]]:
    """Lazily load and cache the exported sklearn Pipeline and metadata JSON."""
    global _pipeline, _metadata

    if force_reload or _pipeline is None or _metadata is None:
        if not PIPELINE_PATH.exists():
            raise FileNotFoundError(
                f"Model pipeline not found at {PIPELINE_PATH}. "
                "Execute notebooks/churn_experiment.ipynb to generate it."
            )
        if not METADATA_PATH.exists():
            raise FileNotFoundError(
                f"Model metadata not found at {METADATA_PATH}. "
                "Execute notebooks/churn_experiment.ipynb to generate it."
            )
        _pipeline = joblib.load(PIPELINE_PATH)
        with METADATA_PATH.open("r", encoding="utf-8") as f:
            _metadata = json.load(f)

    return _pipeline, _metadata


def _risk_level(probability: float) -> str:
    """Map churn probability to a business risk tier."""
    if probability >= 0.70:
        return "High"
    if probability >= 0.40:
        return "Medium"
    return "Low"


def inference(
    data: dict[str, Any] | pd.DataFrame,
    threshold: float | None = None,
) -> list[dict[str, Any]]:
    """Predict customer churn for a single record dict or a batch DataFrame.

    Parameters
    ----------
    data : dict | pd.DataFrame
        Single customer dictionary or batch DataFrame containing the 19 raw
        Telco feature columns (extra ``customerID`` / ``Churn`` columns allowed).
    threshold : float | None, optional
        Custom probability cutoff in ``[0, 1]``. Defaults to the optimal
        threshold saved in ``model/metadata.json``.

    Returns
    -------
    list[dict]
        One prediction dictionary per input row containing:
        ``churn_prediction``, ``churn_label``, ``churn_probability``,
        ``risk_level``, and ``threshold_used``.
    """
    pipeline, metadata = load_artifacts()

    if isinstance(data, dict):
        df = pd.DataFrame([data])
    elif isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        raise TypeError(
            f"Expected dict or pandas.DataFrame for inference, got {type(data).__name__}."
        )

    if df.empty:
        return []

    cutoff = float(metadata["threshold"]) if threshold is None else float(threshold)
    if not 0.0 <= cutoff <= 1.0:
        raise ValueError(f"Threshold must be between 0.0 and 1.0, got {cutoff}.")

    features = prepare_features(df)
    probabilities = pipeline.predict_proba(features)[:, 1]

    results: list[dict[str, Any]] = []
    for raw_prob in probabilities:
        prob = float(np.clip(raw_prob, 0.0, 1.0))
        pred = int(prob >= cutoff)
        results.append(
            {
                "churn_prediction": pred,
                "churn_label": "Churn" if pred == 1 else "Retain",
                "churn_probability": round(prob, 4),
                "risk_level": _risk_level(prob),
                "threshold_used": round(cutoff, 4),
            }
        )
    return results


def _clean_feature_name(transformed_name: str) -> str:
    """Convert ColumnTransformer output names into readable labels."""
    if "__" in transformed_name:
        _, name = transformed_name.split("__", 1)
    else:
        name = transformed_name

    if name in _PRETTY_NAMES:
        return _PRETTY_NAMES[name]

    for raw_col, label in _PRETTY_NAMES.items():
        if name.startswith(f"{raw_col}_"):
            category = name[len(raw_col) + 1 :]
            return f"{label} = {category}"

    return name.replace("_", " ")


def explain_prediction(record: dict[str, Any], top_k: int = 5) -> list[dict[str, Any]]:
    """Return top local churn risk and protective drivers for a single record.

    Uses exact linear log-odds contributions for linear models, SHAP TreeExplainer
    when installed and supported for tree models, and falls back cleanly to exact
    single-feature marginal probability sensitivity against reference baselines.
    """
    pipeline, metadata = load_artifacts()
    top_k = max(1, int(top_k))

    df_single = pd.DataFrame([record])
    features = prepare_features(df_single)

    preprocessor = pipeline.named_steps.get("preprocessor")
    model = pipeline.named_steps.get("model")

    # 1) Exact linear contributions when the final estimator exposes coef_.
    if preprocessor is not None and model is not None and hasattr(model, "coef_"):
        x_trans = preprocessor.transform(features)
        if hasattr(x_trans, "toarray"):
            x_vec = x_trans.toarray().ravel()
        else:
            x_vec = np.asarray(x_trans).ravel()
        coefs = np.asarray(model.coef_).ravel()
        names = preprocessor.get_feature_names_out()

        contribs = coefs * x_vec
        ranked_idx = np.argsort(np.abs(contribs))[::-1]

        explanations: list[dict[str, Any]] = []
        for idx in ranked_idx:
            impact = float(contribs[idx])
            if abs(impact) < 1e-6:
                continue
            explanations.append(
                {
                    "feature": _clean_feature_name(str(names[idx])),
                    "value": "Active" if x_vec[idx] == 1.0 else f"{x_vec[idx]:.2f}",
                    "impact": round(impact, 4),
                    "direction": "Increases risk" if impact > 0 else "Reduces risk",
                    "method": "linear_contribution",
                }
            )
            if len(explanations) >= top_k:
                break
        if explanations:
            return explanations

    # 2) Optional lightweight SHAP explanation if shap is installed for tree models.
    try:
        import shap  # type: ignore[import-not-found]

        if preprocessor is not None and model is not None:
            x_trans = preprocessor.transform(features)
            if hasattr(x_trans, "toarray"):
                x_dense = x_trans.toarray()
            else:
                x_dense = np.asarray(x_trans)
            explainer = shap.TreeExplainer(model)
            shap_vals = explainer.shap_values(x_dense)
            if isinstance(shap_vals, list):
                sv = np.asarray(shap_vals[1]).ravel()
            else:
                arr = np.asarray(shap_vals)
                sv = arr[0, :, 1] if arr.ndim == 3 else arr.ravel()
            names = preprocessor.get_feature_names_out()
            ranked_idx = np.argsort(np.abs(sv))[::-1][:top_k]
            return [
                {
                    "feature": _clean_feature_name(str(names[i])),
                    "value": f"{x_dense[0, i]:.2f}",
                    "impact": round(float(sv[i]), 4),
                    "direction": "Increases risk" if sv[i] > 0 else "Reduces risk",
                    "method": "shap",
                }
                for i in ranked_idx
                if abs(float(sv[i])) > 1e-6
            ]
    except Exception:
        pass

    # 3) Model-agnostic marginal probability sensitivity fallback.
    baselines = dict(_DEFAULT_BASELINES)
    baselines.update(metadata.get("feature_baselines", {}))

    base_prob = float(pipeline.predict_proba(features)[0, 1])
    drivers: list[dict[str, Any]] = []

    perturbed_rows: list[dict[str, Any]] = []
    perturbed_meta: list[tuple[str, Any]] = []
    for col in REQUIRED_COLUMNS:
        if col not in record:
            continue
        row_copy = {k: record[k] for k in REQUIRED_COLUMNS if k in record}
        baseline_val = baselines.get(col)
        if row_copy.get(col) == baseline_val:
            continue
        row_copy[col] = baseline_val
        # Keep TotalCharges consistent when perturbing tenure or MonthlyCharges.
        if col in ("tenure", "MonthlyCharges"):
            try:
                t = max(float(row_copy["tenure"]), 1.0)
                m = float(row_copy["MonthlyCharges"])
                row_copy["TotalCharges"] = round(t * m, 2)
            except (TypeError, ValueError):
                pass
        perturbed_rows.append(row_copy)
        perturbed_meta.append((col, record.get(col)))

    if not perturbed_rows:
        return []

    perturbed_features = prepare_features(pd.DataFrame(perturbed_rows))
    perturbed_probs = pipeline.predict_proba(perturbed_features)[:, 1]

    for (col, actual_val), p_alt in zip(perturbed_meta, perturbed_probs):
        delta = base_prob - float(p_alt)
        if abs(delta) < 1e-5:
            continue
        drivers.append(
            {
                "feature": _PRETTY_NAMES.get(col, col),
                "value": actual_val,
                "impact": round(delta, 4),
                "direction": "Increases risk" if delta > 0 else "Reduces risk",
                "method": "marginal_sensitivity",
            }
        )

    drivers.sort(key=lambda d: abs(d["impact"]), reverse=True)
    return drivers[:top_k]
