"""Unit and edge-case tests for preprocessing and inference contracts."""

from __future__ import annotations

import pandas as pd
import pytest

from model.predict import explain_prediction, inference, load_artifacts
from model.preprocess import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    REQUIRED_COLUMNS,
    prepare_features,
)


def _sample_record(**overrides) -> dict:
    record = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.5,
        "TotalCharges": 1026.0,
    }
    record.update(overrides)
    return record


def test_single_dict_inference_schema_and_bounds():
    results = inference(_sample_record())
    assert isinstance(results, list)
    assert len(results) == 1

    res = results[0]
    expected_keys = {
        "churn_prediction",
        "churn_label",
        "churn_probability",
        "risk_level",
        "threshold_used",
    }
    assert set(res.keys()) == expected_keys
    assert res["churn_prediction"] in (0, 1)
    assert res["churn_label"] == ("Churn" if res["churn_prediction"] == 1 else "Retain")
    assert isinstance(res["churn_probability"], float)
    assert 0.0 <= res["churn_probability"] <= 1.0
    assert res["risk_level"] in ("Low", "Medium", "High")
    assert isinstance(res["threshold_used"], float)


def test_batch_dataframe_inference_preserves_row_count():
    rows = [
        _sample_record(tenure=1, Contract="Month-to-month", MonthlyCharges=99.0, TotalCharges=99.0),
        _sample_record(
            tenure=60,
            Contract="Two year",
            PaymentMethod="Bank transfer (automatic)",
            OnlineSecurity="Yes",
            TechSupport="Yes",
            MonthlyCharges=55.0,
            TotalCharges=3300.0,
        ),
        _sample_record(tenure=24, Contract="One year", TotalCharges="1800.5"),
    ]
    df = pd.DataFrame(rows)
    results = inference(df)
    assert len(results) == len(df)
    # High-risk profile should have strictly higher churn probability than loyal profile
    assert results[0]["churn_probability"] > results[1]["churn_probability"]


def test_edge_cases_blank_total_charges_zero_tenure_and_extra_columns():
    edge = _sample_record(
        customerID="0001-EDGE",
        Churn="Yes",
        tenure=0,
        MonthlyCharges=45.25,
        TotalCharges=" ",
    )
    fe = prepare_features(pd.DataFrame([edge]))
    assert list(fe.columns) == NUMERIC_FEATURES + CATEGORICAL_FEATURES
    assert fe.loc[0, "TotalCharges"] == pytest.approx(45.25)
    assert fe.loc[0, "avg_monthly_spend"] == pytest.approx(45.25)
    assert fe.loc[0, "tenure_group"] == "0-12"
    assert fe.loc[0, "num_services"] == 2  # OnlineBackup + StreamingTV
    assert fe.loc[0, "is_auto_pay"] == 0

    results = inference(edge)
    assert len(results) == 1
    assert 0.0 <= results[0]["churn_probability"] <= 1.0


def test_engineered_auto_pay_and_tenure_buckets():
    df = pd.DataFrame(
        [
            _sample_record(tenure=0, PaymentMethod="Credit card (automatic)"),
            _sample_record(tenure=12, PaymentMethod="Bank transfer (automatic)"),
            _sample_record(tenure=20, PaymentMethod="Mailed check"),
            _sample_record(tenure=36, PaymentMethod="Electronic check"),
            _sample_record(tenure=60, PaymentMethod="Credit card (automatic)"),
        ]
    )
    fe = prepare_features(df)
    assert list(fe["tenure_group"]) == ["0-12", "0-12", "13-24", "25-48", "49+"]
    assert list(fe["is_auto_pay"]) == [1, 1, 0, 0, 1]


def test_custom_threshold_override_flips_prediction():
    record = _sample_record()
    low_cut = inference(record, threshold=0.01)[0]
    high_cut = inference(record, threshold=0.99)[0]

    assert low_cut["churn_prediction"] == 1
    assert low_cut["churn_label"] == "Churn"
    assert low_cut["threshold_used"] == pytest.approx(0.01)

    assert high_cut["churn_prediction"] == 0
    assert high_cut["churn_label"] == "Retain"
    assert high_cut["threshold_used"] == pytest.approx(0.99)


def test_missing_required_columns_raises_value_error():
    bad_df = pd.DataFrame([_sample_record()]).drop(columns=["Contract", "MonthlyCharges"])
    with pytest.raises(ValueError) as exc_info:
        prepare_features(bad_df)
    msg = str(exc_info.value)
    assert "Contract" in msg
    assert "MonthlyCharges" in msg

    with pytest.raises(ValueError):
        inference(bad_df)


def test_explain_prediction_and_metadata_contract():
    _, metadata = load_artifacts()
    assert metadata["feature_columns"] == REQUIRED_COLUMNS
    assert "threshold" in metadata
    assert "test_metrics" in metadata

    drivers = explain_prediction(_sample_record(tenure=2, MonthlyCharges=95.0, TotalCharges=190.0), top_k=5)
    assert isinstance(drivers, list)
    assert 1 <= len(drivers) <= 5
    for d in drivers:
        assert {"feature", "value", "impact", "direction"} <= set(d.keys())
        assert d["direction"] in ("Increases risk", "Reduces risk")
