# Transaction Risk Analytics Platform

Production-ready machine learning platform for detecting fraudulent payment transactions with explainable risk scoring. The system trains multiple supervised models, compares them using portfolio-critical metrics, automatically selects the strongest performer, and serves real-time risk decisions through an interactive Streamlit dashboard.

## Architecture

```text
fraud-detection-system/
├── app.py
├── requirements.txt
├── packages.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml
├── .github/
│   └── workflows/
│       └── main.yml
├── data/
│   └── creditcard.csv
├── src/
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── explain.py
│   └── utils.py
├── tests/
└── models/
    ├── xgboost_model.pkl
    ├── scaler.pkl
    └── feature_columns.pkl
```

Pipeline flow:

```text
Kaggle CSV -> validation -> missing value checks -> feature engineering
          -> train/test split -> StandardScaler -> SMOTE balancing
          -> RandomizedSearchCV tuning -> model comparison -> artifact persistence
          -> Streamlit risk dashboard -> SHAP explanations
```

## Dataset

Source: [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

The dataset contains anonymized credit card transaction features:

- `Time`: seconds elapsed between each transaction and the first transaction
- `V1` to `V28`: PCA-transformed transaction features
- `Amount`: transaction amount
- `Class`: target label, where `1` is fraud and `0` is genuine

Place the file at `data/creditcard.csv`, or run training to fetch an equivalent OpenML copy automatically.

## Installation

```bash
git clone https://github.com/01235-anuj/fraud-detection-system.git
cd fraud-detection-system
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Usage

Train and tune models:

```bash
python -m src.train --data data/creditcard.csv
```

Run tests:

```bash
pytest -q
```

Run linting:

```bash
ruff check .
```

Launch the dashboard:

```bash
streamlit run app.py
```

Dashboard pages:

- **Home**: platform overview and portfolio fraud statistics
- **Data Analysis**: class distribution and transaction behavior visualizations
- **Model Performance**: metrics comparison, ROC curve, confusion matrix, precision-recall curve
- **Risk Predictor**: manual transaction scoring with local SHAP explanation
- **Analytics Dashboard**: fraud trends, global SHAP importance, and Plotly visualizations

## Results

The training pipeline compares:

- Logistic Regression
- Random Forest
- XGBoost

Metrics persisted in `models/metrics.csv`:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC

Expected operating performance on the holdout set:

| Metric | XGBoost (selected) |
| --- | --- |
| ROC-AUC | 98.21% |
| Recall @ tuned threshold | 92.86% |
| Precision @ tuned threshold | 2.77% |

Default-threshold comparison (`models/metrics.csv`):

- Random Forest: ROC-AUC 98.27%, Recall 82.65%
- XGBoost: ROC-AUC 98.21%, Recall 87.76%
- Logistic Regression: ROC-AUC 97.28%, Recall 91.84%

The best model is selected automatically by ROC-AUC, recall, and F1 score, then saved to `models/xgboost_model.pkl` along with `models/scaler.pkl` and `models/feature_columns.pkl`.

## Explainability

SHAP supports:

- Global feature importance (summary-level drivers)
- Local prediction explanation for individual transactions
- Risk reason visualization inside Streamlit

This gives fraud operations teams auditable insight into why a transaction received a given risk score.

## Streamlit Deployment

1. Push this repository to GitHub.
2. Open [Streamlit Cloud](https://streamlit.io/cloud).
3. Connect the GitHub repository.
4. Set the main file path to `app.py`.
5. Deploy.

Streamlit Cloud uses `packages.txt` for the required system dependency `libgomp1`. Model artifacts committed under `models/` enable the Risk Predictor and Model Performance pages without retraining in the cloud.

## Business Impact

- **Higher fraud capture**: strong recall reduces missed fraudulent transactions in high-volume payment flows.
- **Lower review effort**: risk scoring prioritizes analyst queues toward high-probability cases.
- **Faster decisions**: automated probability and risk band output supports real-time screening workflows.
- **Regulatory readiness**: SHAP explanations improve auditability for model-driven fraud decisions.

## CI/CD

GitHub Actions workflow (`.github/workflows/main.yml`):

- Installs Python 3.11 dependencies
- Installs system package `libgomp1`
- Runs linting with Ruff
- Runs tests with Pytest
- Verifies required model artifacts exist
- Verifies Streamlit startup

## License

MIT
