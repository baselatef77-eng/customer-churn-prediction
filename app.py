"""Streamlit Web Application — Customer Churn Prediction.

Author: Basel Atef El-Wan (Route AI/ML Final Project 3.3 — Solo Project)
Entry point: streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from model.predict import explain_prediction, inference, load_artifacts
from model.preprocess import REQUIRED_COLUMNS

ASSETS_DIR = ROOT_DIR / "assets"

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle theme-neutral styling that adapts cleanly to both light & dark modes
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.6rem; padding-bottom: 2.2rem; }
    .info-card {
        border: 1px solid rgba(128, 128, 128, 0.25);
        background: rgba(128, 128, 128, 0.06);
        border-radius: 10px;
        padding: 0.9rem 1rem;
        margin-top: 0.6rem;
    }
    .info-card h4 { margin: 0 0 0.45rem 0; font-size: 0.95rem; }
    .info-card p { margin: 0.2rem 0; font-size: 0.85rem; }
    .risk-badge {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .risk-high { background: rgba(231, 111, 81, 0.2); color: #E76F51; border: 1px solid #E76F51; }
    .risk-medium { background: rgba(233, 196, 106, 0.22); color: #C9971C; border: 1px solid #C9971C; }
    .risk-low { background: rgba(42, 157, 143, 0.2); color: #2A9D8F; border: 1px solid #2A9D8F; }
    .driver-row {
        padding: 0.45rem 0.7rem;
        border-radius: 8px;
        margin-bottom: 0.4rem;
        border: 1px solid rgba(128, 128, 128, 0.18);
        background: rgba(128, 128, 128, 0.04);
    }
    .rec-item {
        padding: 0.55rem 0.8rem;
        border-left: 3px solid #2A9D8F;
        border-radius: 4px;
        background: rgba(42, 157, 143, 0.07);
        margin-bottom: 0.45rem;
        font-size: 0.92rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Option lists & preset customer profiles
# ---------------------------------------------------------------------------
DEFAULT_PROFILE: dict[str, Any] = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 65.0,
    "TotalCharges": 780.0,
}

HIGH_RISK_PROFILE: dict[str, Any] = {
    "gender": "Male",
    "SeniorCitizen": 1,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "Yes",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 98.5,
    "TotalCharges": 197.0,
}

LOYAL_PROFILE: dict[str, Any] = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "Yes",
    "tenure": 64,
    "PhoneService": "Yes",
    "MultipleLines": "Yes",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "Yes",
    "DeviceProtection": "Yes",
    "TechSupport": "Yes",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Two year",
    "PaperlessBilling": "No",
    "PaymentMethod": "Bank transfer (automatic)",
    "MonthlyCharges": 58.2,
    "TotalCharges": 3724.8,
}

SAMPLE_BATCH_ROWS: list[dict[str, Any]] = [
    {"customerID": "SAMPLE-001", **HIGH_RISK_PROFILE},
    {"customerID": "SAMPLE-002", **LOYAL_PROFILE},
    {"customerID": "SAMPLE-003", **DEFAULT_PROFILE},
    {
        "customerID": "SAMPLE-004",
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 28,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "No",
        "DeviceProtection": "Yes",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "One year",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Credit card (automatic)",
        "MonthlyCharges": 84.3,
        "TotalCharges": 2360.4,
    },
    {
        "customerID": "SAMPLE-005",
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 0,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "No",
        "OnlineSecurity": "No internet service",
        "OnlineBackup": "No internet service",
        "DeviceProtection": "No internet service",
        "TechSupport": "No internet service",
        "StreamingTV": "No internet service",
        "StreamingMovies": "No internet service",
        "Contract": "Month-to-month",
        "PaperlessBilling": "No",
        "PaymentMethod": "Mailed check",
        "MonthlyCharges": 20.0,
        "TotalCharges": " ",
    },
]

FIELD_PREFIX = "cust_"


def _apply_profile(profile: dict[str, Any]) -> None:
    """Populate Streamlit session_state widget values from a customer profile."""
    for key, val in profile.items():
        st.session_state[f"{FIELD_PREFIX}{key}"] = val
    st.session_state["active_record"] = dict(profile)


def _init_session_state() -> None:
    for key, val in DEFAULT_PROFILE.items():
        state_key = f"{FIELD_PREFIX}{key}"
        if state_key not in st.session_state:
            st.session_state[state_key] = val


@st.cache_resource(show_spinner=False)
def _cached_artifacts() -> tuple[Any, dict[str, Any]]:
    return load_artifacts()


def _build_recommendations(record: dict[str, Any], prob: float) -> list[str]:
    """Generate actionable, attribute-driven retention strategies."""
    recs: list[str] = []
    if record.get("Contract") == "Month-to-month":
        recs.append(
            "**Contract Upgrade Offer:** Propose a 1-year or 2-year plan with a 10–15% loyalty discount to reduce month-to-month churn exposure."
        )
    if record.get("PaymentMethod") == "Electronic check":
        recs.append(
            "**Auto-Pay Incentive:** Offer a one-time bill credit ($5–$10) to switch from Electronic check to automatic bank transfer or credit card."
        )
    if record.get("InternetService") == "Fiber optic":
        if record.get("TechSupport") == "No" or record.get("OnlineSecurity") == "No":
            recs.append(
                "**Protection Bundle:** Bundle **Tech Support** and **Online Security** at a promotional rate for the first 3 months to boost stickiness."
            )
        if float(record.get("MonthlyCharges", 0)) >= 80:
            recs.append(
                "**Price-Value Review:** Audit high fiber-optic monthly charges (≥$80) and consider right-sizing the streaming/tier package before renewal."
            )
    elif record.get("TechSupport") == "No" and record.get("InternetService") == "DSL":
        recs.append(
            "**Support Check-In:** Include complimentary priority Tech Support onboarding for 60 days to prevent frustration-driven cancellation."
        )

    if int(record.get("tenure", 0)) <= 12:
        recs.append(
            "**Early-Lifecycle Care:** Trigger a proactive customer-success check-in (first 12 months represent the highest churn window)."
        )

    if not recs:
        if prob >= 0.40:
            recs.append(
                "**Proactive Engagement:** Schedule a personalized satisfaction survey and present tailored loyalty perks before the next billing cycle."
            )
        else:
            recs.append(
                "**Loyalty Reinforcement:** Maintain regular service quality and consider offering referral rewards or multi-year renewal perks."
            )
    return recs


# ---------------------------------------------------------------------------
# Load artifacts safely
# ---------------------------------------------------------------------------
try:
    _, metadata = _cached_artifacts()
except Exception as exc:
    st.error(
        f"Could not load model artifacts from `model/`. "
        f"Please ensure `churn_pipeline.pkl` and `metadata.json` exist. Details: {exc}"
    )
    st.stop()

_init_session_state()

default_threshold = float(metadata.get("threshold", 0.50))
test_metrics = metadata.get("test_metrics", {})

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## Churn Controls")
    threshold = st.slider(
        "Churn Alert Threshold",
        min_value=0.10,
        max_value=0.90,
        value=round(default_threshold, 2),
        step=0.01,
        help=(
            "Customers with predicted churn probability ≥ this cutoff are flagged "
            f"as 'Churn'. Optimal OOF-CV threshold: {default_threshold:.2f}."
        ),
    )
    st.caption(
        f"Model default cutoff: **{default_threshold:.2f}** · "
        "Lower = higher Recall (catch more churners), Higher = higher Precision."
    )

    st.markdown(
        f"""
        <div class="info-card">
            <h4>Model Summary</h4>
            <p><b>Winner:</b> {metadata.get('model_name', 'N/A')}</p>
            <p><b>ROC-AUC:</b> {test_metrics.get('roc_auc', 0.0):.4f}</p>
            <p><b>PR-AUC:</b> {test_metrics.get('pr_auc', 0.0):.4f}</p>
            <p><b>Recall:</b> {test_metrics.get('recall', 0.0):.4f}</p>
            <p><b>F1-Score:</b> {test_metrics.get('f1', 0.0):.4f}</p>
            <p><b>Strategy:</b> {metadata.get('imbalance_strategy', 'N/A')}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.caption("Built by **Basel Atef Alwani Kareem**\n\nRoute AI/ML Final Project 3.3 (Solo Project)")

# ---------------------------------------------------------------------------
# Main Header
# ---------------------------------------------------------------------------
st.title("Customer Churn Prediction")
st.markdown(
    "Predict telecom customer churn risk, inspect local drivers, score customer cohorts in batch, "
    "and review holdout model evaluation — powered by the IBM Telco Customer Churn dataset."
)

tab_single, tab_batch, tab_insights = st.tabs(
    [
        "Single Customer Prediction",
        "Batch CSV Upload",
        "Model Insights & Evaluation",
    ]
)

# ---------------------------------------------------------------------------
# TAB 1 — Single Customer Prediction
# ---------------------------------------------------------------------------
with tab_single:
    st.markdown("#### Quick Presets")
    p_col1, p_col2, p_col3, p_spacer = st.columns([1.3, 1.15, 1.05, 2.5])
    p_col1.button(
        "Load High-Risk Profile",
        on_click=_apply_profile,
        args=(HIGH_RISK_PROFILE,),
        width="stretch",
    )
    p_col2.button(
        "Load Loyal Profile",
        on_click=_apply_profile,
        args=(LOYAL_PROFILE,),
        width="stretch",
    )
    p_col3.button(
        "Reset Defaults",
        on_click=_apply_profile,
        args=(DEFAULT_PROFILE,),
        width="stretch",
    )

    yes_no = ["Yes", "No"]
    internet_opts = ["No", "No internet service", "Yes"]
    multiple_lines_opts = ["No", "No phone service", "Yes"]

    with st.form("single_customer_form"):
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("##### Account & Demographics")
            gender = st.selectbox("Gender", ["Female", "Male"], key=f"{FIELD_PREFIX}gender")
            senior = st.selectbox(
                "Senior Citizen",
                [0, 1],
                format_func=lambda v: "Yes (1)" if v == 1 else "No (0)",
                key=f"{FIELD_PREFIX}SeniorCitizen",
            )
            partner = st.selectbox("Partner", yes_no, key=f"{FIELD_PREFIX}Partner")
            dependents = st.selectbox("Dependents", yes_no, key=f"{FIELD_PREFIX}Dependents")
            tenure = st.number_input(
                "Tenure (months)",
                min_value=0,
                max_value=120,
                step=1,
                key=f"{FIELD_PREFIX}tenure",
            )
            phone_service = st.selectbox("Phone Service", yes_no, key=f"{FIELD_PREFIX}PhoneService")
            multiple_lines = st.selectbox(
                "Multiple Lines",
                multiple_lines_opts,
                key=f"{FIELD_PREFIX}MultipleLines",
            )

        with c2:
            st.markdown("##### Services")
            internet_service = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"],
                key=f"{FIELD_PREFIX}InternetService",
            )
            online_security = st.selectbox(
                "Online Security", internet_opts, key=f"{FIELD_PREFIX}OnlineSecurity"
            )
            online_backup = st.selectbox(
                "Online Backup", internet_opts, key=f"{FIELD_PREFIX}OnlineBackup"
            )
            device_protection = st.selectbox(
                "Device Protection", internet_opts, key=f"{FIELD_PREFIX}DeviceProtection"
            )
            tech_support = st.selectbox(
                "Tech Support", internet_opts, key=f"{FIELD_PREFIX}TechSupport"
            )
            streaming_tv = st.selectbox(
                "Streaming TV", internet_opts, key=f"{FIELD_PREFIX}StreamingTV"
            )
            streaming_movies = st.selectbox(
                "Streaming Movies", internet_opts, key=f"{FIELD_PREFIX}StreamingMovies"
            )

        with c3:
            st.markdown("##### Billing & Contract")
            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"],
                key=f"{FIELD_PREFIX}Contract",
            )
            paperless = st.selectbox(
                "Paperless Billing", yes_no, key=f"{FIELD_PREFIX}PaperlessBilling"
            )
            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
                key=f"{FIELD_PREFIX}PaymentMethod",
            )
            monthly_charges = st.number_input(
                "Monthly Charges ($)",
                min_value=0.0,
                max_value=500.0,
                step=1.0,
                format="%.2f",
                key=f"{FIELD_PREFIX}MonthlyCharges",
            )
            total_charges = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                max_value=20000.0,
                step=10.0,
                format="%.2f",
                key=f"{FIELD_PREFIX}TotalCharges",
                help="If tenure is 0 and Total Charges is 0, preprocessing uses MonthlyCharges × max(tenure, 1).",
            )

        submitted = st.form_submit_button("Predict Churn Risk", type="primary", width="stretch")

    if submitted:
        st.session_state["active_record"] = {
            "gender": gender,
            "SeniorCitizen": int(senior),
            "Partner": partner,
            "Dependents": dependents,
            "tenure": int(tenure),
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment_method,
            "MonthlyCharges": float(monthly_charges),
            "TotalCharges": (
                " " if (int(tenure) == 0 and float(total_charges) == 0.0) else float(total_charges)
            ),
        }

    active_record = st.session_state.get("active_record")
    if active_record is not None:
        st.divider()
        st.markdown("### Prediction Result")
        try:
            result = inference(active_record, threshold=threshold)[0]
            prob = result["churn_probability"]
            label = result["churn_label"]
            risk = result["risk_level"]

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Prediction", label)
            m2.metric("Churn Probability", f"{prob * 100:.1f}%")
            m3.metric("Risk Tier", risk)
            m4.metric("Threshold Used", f"{result['threshold_used']:.2f}")

            badge_cls = f"risk-{risk.lower()}"
            st.markdown(
                f"Risk Assessment: <span class='risk-badge {badge_cls}'>{risk} Risk</span> &nbsp; "
                f"({'Flagged for retention outreach' if label == 'Churn' else 'Currently below alert threshold'})",
                unsafe_allow_html=True,
            )
            st.progress(min(max(prob, 0.0), 1.0))

            col_exp, col_rec = st.columns(2)
            with col_exp:
                st.markdown("##### Top Local Risk & Protective Drivers")
                drivers = explain_prediction(active_record, top_k=5)
                if drivers:
                    method_label = drivers[0].get("method", "contribution").replace("_", " ")
                    for d in drivers:
                        is_risk = d["impact"] > 0
                        arrow = "▲" if is_risk else "▼"
                        color = "#E76F51" if is_risk else "#2A9D8F"
                        st.markdown(
                            f"""
                            <div class="driver-row">
                                <span style="color:{color}; font-weight:700;">{arrow} {d['direction']}</span>
                                &nbsp;·&nbsp; <b>{d['feature']}</b>
                                <br/>
                                <small>Value: {d['value']} &nbsp;|&nbsp; Impact: {d['impact']:+.4f}</small>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    st.caption(f"Explanation method: `{method_label}`")
                else:
                    st.info("No strong individual deviations detected for this profile.")

            with col_rec:
                st.markdown("##### Recommended Retention Actions")
                for rec in _build_recommendations(active_record, prob):
                    st.markdown(f"<div class='rec-item'>{rec}</div>", unsafe_allow_html=True)
        except Exception as exc:
            st.error(f"Prediction failed. Please review input values. Details: {exc}")
    else:
        st.info("Adjust the customer attributes above (or click a quick preset) and press **Predict Churn Risk**.")

# ---------------------------------------------------------------------------
# TAB 2 — Batch CSV Upload
# ---------------------------------------------------------------------------
with tab_batch:
    st.markdown("#### Score Multiple Customers via CSV")
    st.markdown(
        "Upload a `.csv` file containing the 19 required raw Telco feature columns "
        "(`customerID` is optional and preserved if present; `Churn` is ignored if included)."
    )

    sample_df = pd.DataFrame(SAMPLE_BATCH_ROWS)
    st.download_button(
        label="Download Sample CSV Template (5 rows)",
        data=sample_df.to_csv(index=False).encode("utf-8"),
        file_name="telco_churn_sample_template.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader(
        "Upload Customer CSV",
        type=["csv"],
        help="File must include all 19 required feature columns.",
    )

    if uploaded_file is not None:
        try:
            raw_batch = pd.read_csv(uploaded_file)
            if raw_batch.empty:
                st.warning("The uploaded CSV file has no rows. Please upload a non-empty file.")
            else:
                missing_cols = [c for c in REQUIRED_COLUMNS if c not in raw_batch.columns]
                if missing_cols:
                    st.error(
                        "Missing required column(s) in uploaded CSV: "
                        + ", ".join(f"`{c}`" for c in missing_cols)
                    )
                    st.info(
                        "Download the **Sample CSV Template** above to check the exact expected schema."
                    )
                else:
                    preds = inference(raw_batch, threshold=threshold)
                    preds_df = pd.DataFrame(preds)
                    scored_df = pd.concat([raw_batch.reset_index(drop=True), preds_df], axis=1)

                    total_n = len(scored_df)
                    churn_n = int((scored_df["churn_prediction"] == 1).sum())
                    churn_rate = (churn_n / total_n) * 100
                    high_risk_n = int((scored_df["risk_level"] == "High").sum())

                    k1, k2, k3, k4 = st.columns(4)
                    k1.metric("Total Customers", f"{total_n:,}")
                    k2.metric("Predicted Churners", f"{churn_n:,}")
                    k3.metric("Predicted Churn Rate", f"{churn_rate:.1f}%")
                    k4.metric("High-Risk Count (≥70%)", f"{high_risk_n:,}")

                    st.markdown("##### Filter Scored Customers")
                    f1, f2 = st.columns(2)
                    risk_filter = f1.multiselect(
                        "Risk Level",
                        options=["High", "Medium", "Low"],
                        default=["High", "Medium", "Low"],
                    )
                    pred_filter = f2.selectbox(
                        "Prediction",
                        options=["All", "Churn", "Retain"],
                        index=0,
                    )

                    filtered = scored_df[scored_df["risk_level"].isin(risk_filter)].copy()
                    if pred_filter != "All":
                        filtered = filtered[filtered["churn_label"] == pred_filter]
                    filtered = filtered.sort_values("churn_probability", ascending=False)

                    priority_cols = [
                        c
                        for c in [
                            "customerID",
                            "churn_label",
                            "churn_probability",
                            "risk_level",
                            "Contract",
                            "tenure",
                            "MonthlyCharges",
                            "PaymentMethod",
                        ]
                        if c in filtered.columns
                    ]
                    other_cols = [c for c in filtered.columns if c not in priority_cols]
                    display_df = filtered[priority_cols + other_cols]

                    st.dataframe(display_df, width="stretch", hide_index=True)

                    st.download_button(
                        label="Download Scored CSV",
                        data=scored_df.to_csv(index=False).encode("utf-8"),
                        file_name="churn_predictions_scored.csv",
                        mime="text/csv",
                        type="primary",
                    )
        except pd.errors.EmptyDataError:
            st.error("The uploaded file appears to be empty or unreadable as CSV.")
        except Exception as exc:
            st.error(
                "Could not process the uploaded CSV file. Verify formatting and column types. "
                f"Details: {exc}"
            )

# ---------------------------------------------------------------------------
# TAB 3 — Model Insights & Evaluation
# ---------------------------------------------------------------------------
with tab_insights:
    st.markdown("#### Holdout Test Performance")
    i1, i2, i3, i4, i5, i6 = st.columns(6)
    i1.metric("Accuracy", f"{test_metrics.get('accuracy', 0.0):.4f}")
    i2.metric("Precision", f"{test_metrics.get('precision', 0.0):.4f}")
    i3.metric("Recall", f"{test_metrics.get('recall', 0.0):.4f}")
    i4.metric("F1-Score", f"{test_metrics.get('f1', 0.0):.4f}")
    i5.metric("ROC-AUC", f"{test_metrics.get('roc_auc', 0.0):.4f}")
    i6.metric("PR-AUC", f"{test_metrics.get('pr_auc', 0.0):.4f}")

    dummy_acc = metadata.get("dummy_baseline_accuracy", 0.7346)
    st.info(
        f"**Why accuracy alone is misleading:** Always predicting **Retain** achieves "
        f"**{dummy_acc * 100:.1f}% accuracy** on this imbalanced dataset while missing **100% of churners**. "
        f"Our winning model (`{metadata.get('model_name')}` @ threshold `{default_threshold:.2f}`) "
        "optimizes ranking and F1/Recall so retention teams actually reach at-risk customers."
    )

    # Comparison table from metadata
    comp_rows = []
    if metadata.get("baseline_logreg_metrics"):
        comp_rows.append(
            {
                "Model": "Baseline LogReg (unweighted)",
                "Threshold": "0.50",
                **metadata["baseline_logreg_metrics"],
            }
        )
    if metadata.get("test_metrics_default_050"):
        comp_rows.append(
            {
                "Model": f"{metadata.get('model_name')} (default cutoff)",
                "Threshold": "0.50",
                **metadata["test_metrics_default_050"],
            }
        )
    if test_metrics:
        comp_rows.append(
            {
                "Model": f"{metadata.get('model_name')} (optimal cutoff)",
                "Threshold": f"{default_threshold:.2f}",
                **test_metrics,
            }
        )
    if comp_rows:
        st.markdown("##### Holdout Comparison")
        st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

    cv_results = metadata.get("cv_results")
    if cv_results:
        with st.expander("View 5-Fold Stratified CV Experiment Table"):
            st.dataframe(pd.DataFrame(cv_results), width="stretch", hide_index=True)

    st.markdown("#### Evaluation Visuals")
    eval_plots = [
        ("confusion_matrix.png", "Holdout Confusion Matrix (Default vs. Optimal Threshold)"),
        ("roc_pr_curves.png", "ROC & Precision-Recall Curves (Holdout Set)"),
        ("threshold_tuning.png", "Precision / Recall / F1 vs. Decision Threshold"),
        ("feature_importance.png", "Top 15 Global Feature Drivers"),
    ]
    row1 = st.columns(2)
    row2 = st.columns(2)
    for col, (filename, caption) in zip([*row1, *row2], eval_plots):
        path = ASSETS_DIR / filename
        with col:
            if path.exists():
                st.image(str(path), caption=caption, width="stretch")
            else:
                st.warning(f"Chart missing: `assets/{filename}`")

    st.markdown("#### Exploratory Data Analysis (EDA)")
    eda_plots = [
        ("churn_distribution.png", "Target Class Distribution"),
        ("numeric_distributions.png", "Numeric Feature Distributions by Churn"),
        ("categorical_churn_rates.png", "Churn Rate by Key Categorical Drivers"),
        ("correlation_heatmap.png", "Correlation Heatmap (Numeric & Engineered Features)"),
    ]
    erow1 = st.columns(2)
    erow2 = st.columns(2)
    for col, (filename, caption) in zip([*erow1, *erow2], eda_plots):
        path = ASSETS_DIR / filename
        with col:
            if path.exists():
                st.image(str(path), caption=caption, width="stretch")
            else:
                st.warning(f"Chart missing: `assets/{filename}`")

    with st.expander("Training & Environment Metadata"):
        st.json(
            {
                "model_name": metadata.get("model_name"),
                "imbalance_strategy": metadata.get("imbalance_strategy"),
                "best_params": metadata.get("best_params"),
                "threshold": metadata.get("threshold"),
                "cv_roc_auc_mean": metadata.get("cv_roc_auc_mean"),
                "cv_roc_auc_std": metadata.get("cv_roc_auc_std"),
                "training_rows": metadata.get("training_rows"),
                "test_rows": metadata.get("test_rows"),
                "python_version": metadata.get("python_version"),
                "sklearn_version": metadata.get("sklearn_version"),
                "numpy_version": metadata.get("numpy_version"),
                "pandas_version": metadata.get("pandas_version"),
                "joblib_version": metadata.get("joblib_version"),
                "xgboost_version": metadata.get("xgboost_version"),
                "trained_at": metadata.get("trained_at"),
            }
        )
