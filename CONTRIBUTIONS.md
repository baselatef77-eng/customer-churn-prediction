# Project Contributions

**Project:** Customer Churn Prediction (Route AI/ML Final Project 3.3)  
**Team Structure:** Solo Project (1 member — 100% individual ownership)

---

## Author & Sole Developer

| Name | Role | Ownership | GitHub Profile |
| :--- | :--- | :---: | :--- |
| **Basel Atef El-Wan** | Sole Developer (Data Science, ML Engineering, App & QA) | 100% | *(Add GitHub profile URL here)* |

---

## Component-by-Component Breakdown

### 1. Data Sourcing, Exploratory Data Analysis & Visualization — **Basel Atef El-Wan**
- Verified the classic 21-column IBM Telco Customer Churn dataset (`data/WA_Fn-UseC_-Telco-Customer-Churn.csv`, 7,043 rows × 21 columns) and excluded target-leaking Cognos export columns.
- Audited data types, duplicate rows, class imbalance, and the 11 blank `" "` entries in `TotalCharges`.
- Produced high-DPI EDA visualizations saved under `assets/` (`churn_distribution.png`, `numeric_distributions.png`, `categorical_churn_rates.png`, `correlation_heatmap.png`) inside `notebooks/churn_experiment.ipynb`.

### 2. Preprocessing & Feature Engineering — **Basel Atef El-Wan**
- Designed and implemented the stateless shared preprocessing contract in `model/preprocess.py` (`prepare_features`, `REQUIRED_COLUMNS`) reused identically by both training and serving to prevent train/serve skew.
- Handled numeric coercion, deterministic `TotalCharges` imputation, whitespace normalization, and schema validation with explicit `ValueError` messages.
- Engineered domain features: `avg_monthly_spend`, `num_services`, `is_auto_pay`, and `tenure_group`.
- Structured leakage-free stratified train/test splitting and wrapped imputation, scaling, and one-hot encoding inside a single `ColumnTransformer`.

### 3. Model Building, Imbalance Handling, Tuning, Evaluation & Export — **Basel Atef El-Wan**
- Built and benchmarked `LogisticRegression` (baseline & balanced), `RandomForestClassifier`, `HistGradientBoostingClassifier`, and `XGBClassifier` using 5-fold `StratifiedKFold`.
- Compared imbalance strategies including class weighting, **in-fold SMOTE** via `imblearn.pipeline.Pipeline`, and out-of-fold probability threshold tuning.
- Performed hyperparameter tuning via `GridSearchCV` and `RandomizedSearchCV` optimizing `roc_auc`.
- Evaluated on the untouched holdout test set using Accuracy, Precision, Recall, F1-score, ROC-AUC, PR-AUC, and Confusion Matrices; documented why accuracy alone is misleading on imbalanced churn data.
- Exported the winning standard `sklearn.pipeline.Pipeline` (`model/churn_pipeline.pkl`), reproducibility metadata (`model/metadata.json`), and evaluation plots (`assets/confusion_matrix.png`, `assets/roc_pr_curves.png`, `assets/threshold_tuning.png`, `assets/feature_importance.png`).

### 4. Streamlit Web Application & Inference Engine — **Basel Atef El-Wan**
- Built `model/predict.py` with cwd-safe artifact resolution, lazy caching via `load_artifacts()`, the required `inference(data, threshold=None)` API, and local explanation helper `explain_prediction()`.
- Developed the responsive multi-tab Streamlit app (`app.py`) featuring:
  - Sidebar live churn threshold control and dynamic model info card
  - Single-customer prediction form with quick presets, risk tier badges, local driver explanations, and attribute-driven retention recommendations
  - Batch CSV upload with downloadable sample template, friendly schema validation, KPI metrics, filtering, and scored CSV export
  - Model Insights & Evaluation tab displaying holdout metrics and saved EDA/evaluation charts

### 5. Automated Testing, Documentation & Deployment Prep — **Basel Atef El-Wan**
- Authored unit and edge-case tests in `tests/test_inference.py` covering schema validation, batch scoring, blank `TotalCharges`, `tenure=0`, extra identifier/target columns, threshold overrides, and local explanations.
- Verified headless Streamlit app rendering and widget interactions using `streamlit.testing.v1.AppTest`.
- Prepared pinned `requirements.txt`, deployment-safe `.gitignore` (keeping model artifacts and charts tracked), and complete submission documentation in `README.md`.
