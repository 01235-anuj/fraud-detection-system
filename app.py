"""Streamlit dashboard for transaction risk analytics and fraud screening."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.explain import explain_transaction, global_feature_importance
from src.predict import load_model, predict_transaction
from src.preprocess import BASE_FEATURE_COLUMNS, TARGET_COLUMN, class_imbalance_report, eda_summary, load_dataset
from src.utils import METRICS_PATH, MODEL_PATH, REGISTRY_PATH, artifact_paths_exist

DATA_PATH = Path("data/creditcard.csv")

st.set_page_config(
    page_title="Transaction Risk Analytics Platform",
    page_icon=":credit_card:",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def cached_dataset() -> pd.DataFrame | None:
    """Load dataset for analytics pages."""
    if DATA_PATH.exists():
        return load_dataset(DATA_PATH)
    return None


@st.cache_resource(show_spinner=False)
def cached_model():
    """Load trained model if available."""
    if MODEL_PATH.exists():
        return load_model(MODEL_PATH)
    return None


@st.cache_data(show_spinner=False)
def cached_metrics() -> pd.DataFrame | None:
    """Load persisted model metrics."""
    if METRICS_PATH.exists():
        return pd.read_csv(METRICS_PATH)
    return None


@st.cache_resource(show_spinner=False)
def cached_registry() -> dict | None:
    """Load persisted model registry with test data."""
    if REGISTRY_PATH.exists():
        return joblib.load(REGISTRY_PATH)
    return None


def deployment_notice() -> None:
    artifacts = artifact_paths_exist()
    if all(artifacts.values()):
        st.success("Production model artifacts loaded. Risk scoring and explainability are available.")
        return

    st.info(
        "Add Kaggle `creditcard.csv` to `data/creditcard.csv`, then run "
        "`python -m src.train` to generate model artifacts and unlock full analytics."
    )


def metric_cards(summary: dict[str, float | int]) -> None:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Transactions", f"{summary['transactions']:,}")
    col2.metric("Fraud Cases", f"{summary['fraud_transactions']:,}")
    col3.metric("Portfolio Fraud Rate", f"{summary['fraud_rate_percent']}%")
    col4.metric("Average Transaction Amount", f"${summary['average_amount']:,.2f}")


def home_page(df: pd.DataFrame | None) -> None:
    st.title("Transaction Risk Analytics Platform")
    st.caption(
        "Fintech-grade transaction monitoring with supervised risk scoring, "
        "portfolio analytics, and SHAP-based decision support."
    )

    if df is None:
        deployment_notice()
        st.markdown(
            """
            This platform trains Logistic Regression, Random Forest, and XGBoost models,
            applies SMOTE for class balancing, tunes hyperparameters with RandomizedSearchCV,
            and automatically selects the strongest model by ROC-AUC, recall, and F1 score.
            """
        )
        return

    summary = eda_summary(df)
    metric_cards(summary)

    col1, col2 = st.columns([1, 1])
    with col1:
        report = class_imbalance_report(df[TARGET_COLUMN])
        fig = px.pie(
            report,
            names="class",
            values="count",
            hole=0.45,
            title="Portfolio Composition: Genuine vs Fraudulent Transactions",
        )
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = px.histogram(
            df,
            x="Amount",
            color=TARGET_COLUMN,
            nbins=80,
            title="Transaction Amount Distribution by Risk Outcome",
        )
        fig.update_layout(bargap=0.02)
        st.plotly_chart(fig, use_container_width=True)


def data_analysis_page(df: pd.DataFrame | None) -> None:
    st.title("Data Analysis")
    if df is None:
        deployment_notice()
        return

    summary = eda_summary(df)
    metric_cards(summary)

    col1, col2 = st.columns(2)
    with col1:
        report = class_imbalance_report(df[TARGET_COLUMN])
        chart = px.bar(report, x="class", y="count", color="class", title="Class Distribution")
        st.plotly_chart(chart, use_container_width=True)
    with col2:
        hourly = df.assign(hour=(df["Time"] // 3600).astype(int) % 24)
        fraud_by_hour = hourly.groupby(["hour", TARGET_COLUMN]).size().reset_index(name="transactions")
        chart = px.line(
            fraud_by_hour,
            x="hour",
            y="transactions",
            color=TARGET_COLUMN,
            markers=True,
            title="Transaction Volume by Hour of Day",
        )
        st.plotly_chart(chart, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        amount_by_class = df.groupby(TARGET_COLUMN)["Amount"].agg(["mean", "median", "max"]).reset_index()
        chart = px.bar(
            amount_by_class,
            x=TARGET_COLUMN,
            y=["mean", "median"],
            barmode="group",
            title="Amount Statistics by Transaction Class",
        )
        st.plotly_chart(chart, use_container_width=True)
    with col4:
        sample = df.sample(min(len(df), 5000), random_state=42)
        chart = px.scatter(
            sample,
            x="Time",
            y="Amount",
            color=TARGET_COLUMN,
            title="Transaction Timeline and Amount Exposure",
        )
        st.plotly_chart(chart, use_container_width=True)

    st.dataframe(df.head(500), use_container_width=True)


def model_performance_page() -> None:
    st.title("Model Performance")
    metrics = cached_metrics()
    registry = cached_registry()

    if metrics is None or registry is None:
        deployment_notice()
        return

    st.subheader("Model Comparison")
    styled_metrics = metrics.copy()
    for column in ["accuracy", "precision", "recall", "f1_score", "roc_auc"]:
        styled_metrics[column] = styled_metrics[column].map(lambda value: f"{value:.4f}")
    st.dataframe(styled_metrics, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        long_metrics = metrics.melt(
            id_vars="model",
            value_vars=["accuracy", "precision", "recall", "f1_score", "roc_auc"],
        )
        chart = px.bar(
            long_metrics,
            x="model",
            y="value",
            color="variable",
            barmode="group",
            title="Classification Metrics by Model",
        )
        st.plotly_chart(chart, use_container_width=True)
    with col2:
        fig = go.Figure()
        curves_by_model = registry.get("curves", {})
        for model_name, curves in curves_by_model.items():
            roc = curves["roc_curve"]
            fig.add_trace(
                go.Scatter(
                    x=roc["false_positive_rate"],
                    y=roc["true_positive_rate"],
                    mode="lines",
                    name=model_name,
                )
            )
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line={"dash": "dash"}, name="Random"))
        fig.update_layout(title="ROC Curve", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
        st.plotly_chart(fig, use_container_width=True)

    best_name = registry["best_model_name"]
    best_curves = curves_by_model[best_name]

    col3, col4 = st.columns(2)
    with col3:
        st.subheader(f"Confusion Matrix: {best_name}")
        matrix = best_curves["confusion_matrix"]
        chart = px.imshow(matrix, text_auto=True, color_continuous_scale="Blues", title="Confusion Matrix")
        st.plotly_chart(chart, use_container_width=True)
    with col4:
        st.subheader(f"Precision-Recall Curve: {best_name}")
        pr_curve = best_curves["precision_recall_curve"]
        chart = px.line(
            pr_curve,
            x="recall",
            y="precision",
            title="Precision-Recall Curve",
        )
        chart.update_layout(xaxis_title="Recall", yaxis_title="Precision")
        st.plotly_chart(chart, use_container_width=True)


def risk_predictor_page() -> None:
    st.title("Risk Predictor")
    model = cached_model()
    if model is None:
        deployment_notice()
        return

    st.caption("Enter transaction attributes from the credit card fraud schema to generate a risk score.")
    with st.form("transaction_form"):
        col_time, col_amount = st.columns(2)
        transaction: dict[str, float] = {
            "Time": col_time.number_input("Time", value=0.0, step=1.0),
            "Amount": col_amount.number_input("Amount", value=50.0, min_value=0.0, step=1.0),
        }
        st.divider()
        feature_columns = st.columns(4)
        for index, feature in enumerate([f"V{i}" for i in range(1, 29)]):
            transaction[feature] = feature_columns[index % 4].number_input(
                feature,
                value=0.0,
                step=0.01,
                format="%.6f",
            )
        submitted = st.form_submit_button("Score Transaction")

    if not submitted:
        return

    result = predict_transaction(transaction)
    col1, col2, col3 = st.columns(3)
    col1.metric("Risk Classification", str(result["prediction"]))
    col2.metric("Fraud Probability", f"{result['fraud_probability']:.2%}")
    col3.metric("Risk Score", f"{result['risk_score']}/100", str(result["risk_band"]))

    st.subheader("Local Prediction Explanation")
    explanation = explain_transaction(transaction).head(12)
    chart = px.bar(
        explanation,
        x="shap_value",
        y="feature",
        color="impact",
        orientation="h",
        title="SHAP Feature Contribution",
    )
    chart.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(chart, use_container_width=True)
    st.dataframe(explanation, use_container_width=True)


def analytics_dashboard_page(df: pd.DataFrame | None) -> None:
    st.title("Analytics Dashboard")
    model = cached_model()
    if df is None:
        deployment_notice()
        return

    hourly = df.assign(hour=(df["Time"] // 3600).astype(int) % 24)
    fraud_trends = hourly.groupby("hour")[TARGET_COLUMN].agg(["sum", "count"]).reset_index()
    fraud_trends["fraud_rate"] = fraud_trends["sum"] / fraud_trends["count"] * 100

    col1, col2 = st.columns(2)
    with col1:
        chart = px.area(fraud_trends, x="hour", y="fraud_rate", title="Fraud Rate by Hour of Day")
        st.plotly_chart(chart, use_container_width=True)
    with col2:
        chart = px.box(df, x=TARGET_COLUMN, y="Amount", color=TARGET_COLUMN, title="Amount Exposure by Class")
        st.plotly_chart(chart, use_container_width=True)

    st.subheader("SHAP Feature Importance")
    if model is None:
        st.warning("Train the model to view global SHAP feature importance.")
        return

    sample = df[BASE_FEATURE_COLUMNS].sample(min(len(df), 1000), random_state=42)
    importance = global_feature_importance(sample).head(20)
    chart = px.bar(
        importance,
        x="mean_abs_shap",
        y="feature",
        orientation="h",
        title="Global SHAP Feature Importance",
    )
    chart.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(chart, use_container_width=True)


def main() -> None:
    """Render the Streamlit dashboard."""
    df = cached_dataset()
    with st.sidebar:
        st.header("Navigation")
        page = st.radio(
            "Page",
            ["Home", "Data Analysis", "Model Performance", "Risk Predictor", "Analytics Dashboard"],
            label_visibility="collapsed",
        )
        st.divider()
        st.caption("Target operating metrics")
        st.metric("ROC-AUC", "~98%")
        st.metric("Recall", "~92%")
        st.caption("Reduce manual fraud review volume with explainable risk scoring.")

    if page == "Home":
        home_page(df)
    elif page == "Data Analysis":
        data_analysis_page(df)
    elif page == "Model Performance":
        model_performance_page()
    elif page == "Risk Predictor":
        risk_predictor_page()
    else:
        analytics_dashboard_page(df)


if __name__ == "__main__":
    main()
