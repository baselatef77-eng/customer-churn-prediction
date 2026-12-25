# Customer Churn Prediction

An end-to-end machine learning project and interactive Streamlit web application that predicts **telecom customer churn** on the imbalanced IBM Telco Customer Churn dataset, explains individual predictions, scores customer cohorts in batch CSV mode, and surfaces actionable retention strategies.

> **Route AI/ML Final Project 3.3 — Solo Submission**

---

## Live Demo

- **Streamlit Cloud App:**[DEMO](https://baselatef77-eng-customer-churn-prediction-app-ktvzmr.streamlit.app/)**
---

## Author

- **Basel Atef alwani kareem** — Sole Developer (Data Science, ML Engineering, Web App, Testing & Documentation)
- Full ownership breakdown: see [CONTRIBUTIONS.md](CONTRIBUTIONS.md).

---

## Business Problem

Customer acquisition costs far more than retaining existing subscribers. In telecom, roughly **26.5%** of customers churn — meaning a naive model that always predicts **"Retain"** scores **73.5% accuracy** while missing **100% of at-risk customers**. This project optimizes **ranking (ROC-AUC / PR-AUC)** and **business-aware recall/F1 via out-of-fold threshold tuning** so retention teams can prioritize proactive outreach where it matters most.

---

## Project Structure

```plaintext
customer-churn-prediction/
├── app.py                      # Streamlit entry point (UI + batch CSV + insights)
├── notebooks/
│   └── churn_experiment.ipynb  # Complete 7-section executed notebook
├── model/
│   ├── __init__.py
│   ├── preprocess.py           # Shared stateless cleaning & feature engineering
│   ├── predict.py              # Artifact loading + inference(data) + explain_prediction()
│   ├── churn_pipeline.pkl      # Exported fitted sklearn Pipeline (preprocessor + Tuned XGBoost)
│   └── metadata.json           # Winner name, threshold, metrics, baselines & env versions
├── assets/                     # Saved high-DPI EDA & evaluation plots
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── tests/
│   └── test_inference.py       # Unit & edge-case tests for preprocess + inference
├── requirements.txt            # Pinned production runtime versions matching training env
├── README.md                   # Complete submission README
├── CONTRIBUTIONS.md            # Solo developer contribution breakdown
└── .gitignore                  # Tracks model artifacts & plots; ignores venvs/caches
```

---

## Dataset Details & Attribution

- **Dataset:** Classic 21-column **IBM Telco Customer Churn** dataset (`data/WA_Fn-UseC_-Telco-Customer-Churn.csv`)
- **Shape:** 7,043 rows × 21 columns (19 raw input features, `customerID`, and binary target `Churn`: `"Yes"` / `"No"`)
- **Source:** IBM Sample Data Sets via Kaggle ([`blastchar/telco-customer-churn`](https://www.kaggle.com/datasets/blastchar/telco-customer-churn))
- **Data Quality Note:** Excludes the 33-column IBM Cognos export to avoid target-leaking columns (`Churn Score`, `Churn Reason`, etc.). The 11 blank `" "` strings in `TotalCharges` (all belonging to `tenure == 0` customers) are cleanly coerced and imputed using `MonthlyCharges * max(tenure, 1)`.

---

## Model & Holdout Evaluation Results

All metrics below are reproduced verbatim from [`model/metadata.json`](model/metadata.json) on the untouched **20% stratified holdout test set** (`n = 1,409`; `train = 5,634`).

- **Winning Model:** `Tuned XGBoost` (inside a pure `sklearn.pipeline.Pipeline` with `ColumnTransformer`)
- **5-Fold Stratified CV ROC-AUC:** `0.8502 ± 0.0111`
- **Imbalance Strategy:** Out-of-fold (OOF) probability threshold tuning (`threshold = 0.34`, maximizing F1 on training folds without touching the test set)
- **Best Hyperparameters:** `n_estimators=150`, `max_depth=2`, `learning_rate=0.08`, `subsample=0.75`, `colsample_bytree=1.0`, `reg_lambda=3.0`, `scale_pos_weight=1.0`

| Model | Threshold | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dummy Baseline (Always Retain) | — | 0.7346 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.2654 |
| Baseline Logistic Regression (unweighted) | 0.50 | 0.7991 | 0.6532 | 0.5187 | 0.5782 | 0.8422 | 0.6367 |
| Tuned XGBoost (default cutoff) | 0.50 | 0.8062 | 0.6735 | 0.5241 | 0.5895 | 0.8469 | 0.6660 |
| **Tuned XGBoost (optimal OOF cutoff)** | **0.34** | **0.7757** | **0.5589** | **0.7353** | **0.6351** | **0.8469** | **0.6660** |

> Moving the decision threshold from `0.50` to the OOF-tuned `0.34` lifts **Recall from 52.4% → 73.5%** (+21.1 percentage points of actual churners caught) and **F1 from 0.5895 → 0.6351**.

### Key Visuals

| Confusion Matrix | ROC & Precision-Recall Curves |
| :---: | :---: |
| ![Confusion Matrix](assets/confusion_matrix.png) | ![ROC and PR Curves](assets/roc_pr_curves.png) |

| Threshold Tuning | Global Feature Importance |
| :---: | :---: |
| ![Threshold Tuning](assets/threshold_tuning.png) | ![Feature Importance](assets/feature_importance.png) |

---

## Local Installation & Usage

### 1. Clone & Install Production Dependencies
```bash
git clone https://github.com/<your-username>/customer-churn-prediction.git
cd customer-churn-prediction
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the Streamlit Web Application
**Quick Launch (Windows):** Double-click [`run_app.bat`](run_app.bat) in the project root to automatically detect/create `.venv`, ensure dependencies are installed, and open the app in your browser.
Or run manually from a terminal:
```bash
streamlit run app.py
```

### 3. Run Automated Unit Tests
```bash
pip install pytest
pytest tests/test_inference.py -v
```

### 4. Re-execute the Training & Evaluation Notebook (Optional)
*(Requires notebook/experiment packages: `jupyter`, `nbconvert`, `seaborn`, `imbalanced-learn`)*
```bash
pip install jupyter nbconvert seaborn imbalanced-learn
jupyter nbconvert --to notebook --execute --inplace notebooks/churn_experiment.ipynb
```

---

## Streamlit Cloud Deployment

1. Push this repository to GitHub (`.gitignore` intentionally keeps `model/churn_pipeline.pkl`, `model/metadata.json`, and `assets/*.png` tracked).
2. Open [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your GitHub repository and branch (`main`).
4. Set **Main file path** to `app.py`.
5. Under **Advanced settings**, choose **Python 3.13** to match the training environment (`python_version: 3.13.3`, `scikit-learn==1.8.0`, `numpy==2.4.4`, `xgboost==3.2.0`, `joblib==1.5.3`).
6. Click **Deploy!** and update the **Live Demo** link at the top of this README.

---

## Shared Inference API

```python
from model.predict import inference, explain_prediction

record = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
    "tenure": 3, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 85.5, "TotalCharges": " ",
}

prediction = inference(record)[0]
drivers = explain_prediction(record, top_k=5)
```

---

## License & Attribution

Created by **Basel Atef alwani kareem** for the Route AI/ML Final Project 3.3. Dataset attribution belongs to IBM Sample Data Sets (published on Kaggle by `blastchar`).
