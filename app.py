from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# 1. CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="HMEQ Credit Default Prediction",
    page_icon="🏦",
    layout="wide",
)

APP_DIR = Path(__file__).resolve().parent
DATA_PATH = APP_DIR / "hmeq.csv"
MODEL_PATH = APP_DIR / "hmeq_logistic_regression_pipeline.joblib"

TARGET = "BAD"

FEATURES = [
    "LOAN",
    "MORTDUE",
    "VALUE",
    "REASON",
    "JOB",
    "YOJ",
    "DEROG",
    "DELINQ",
    "CLAGE",
    "NINQ",
    "CLNO",
    "DEBTINC",
]

NUMERIC_FEATURES = [
    "LOAN", "MORTDUE", "VALUE", "YOJ", "DEROG",
    "DELINQ", "CLAGE", "NINQ", "CLNO", "DEBTINC",
]
CATEGORICAL_FEATURES = ["REASON", "JOB"]

CATEGORY_OPTIONS = {
    "REASON": ["DebtCon", "HomeImp"],
    "JOB": ["Mgr", "Office", "Other", "ProfExe", "Sales", "Self"],
}

st.title("🏦 HMEQ Credit Default Prediction")
st.write(
    "Train a Logistic Regression classification model on the supplied "
    "HMEQ dataset, evaluate it on held-out records, and estimate the "
    "default probability for a new customer."
)
st.warning(
    "Educational prototype only. HMEQ is historical US home-equity loan "
    "data. This model is not validated for real lending decisions or "
    "for use with Rwandan bank customers."
)


# ============================================================
# 2. LOAD DATA, PREPROCESS, TRAIN, AND EVALUATE
# ============================================================

@st.cache_resource(show_spinner=False)
def train_and_evaluate(data_file_mtime: float):
    # Read the exact project dataset.
    data = pd.read_csv(DATA_PATH)

    required_columns = FEATURES + [TARGET]
    missing_columns = [c for c in required_columns if c not in data.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    # Keep only the columns used by this project, in a fixed order.
    data = data[required_columns].copy()

    if data[TARGET].isna().any():
        raise ValueError("The target column BAD contains missing values.")

    # Ensure the target is binary and numeric.
    data[TARGET] = pd.to_numeric(data[TARGET], errors="raise").astype(int)
    if not set(data[TARGET].unique()).issubset({0, 1}):
        raise ValueError("BAD must contain only 0 (no default) and 1 (default).")

    X = data[FEATURES]
    y = data[TARGET]

    # Split before fitting preprocessing to avoid data leakage.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    random_state=42,
                ),
            ),
        ]
    )

    # MODEL TRAINING: the model learns from the training partition here.
    model.fit(X_train, y_train)

    # Evaluate on the held-out test partition.
    probabilities = model.predict_proba(X_test)[:, 1]
    default_threshold = 0.50
    predictions = (probabilities >= default_threshold).astype(int)

    metrics = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1 Score": f1_score(y_test, predictions, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, probabilities),
        "Brier Score": brier_score_loss(y_test, probabilities),
    }

    # Persist the entire pipeline, including imputers, scaler, encoder, and model.
    joblib.dump(model, MODEL_PATH)

    return {
        "model": model,
        "data": data,
        "X_train": X_train,
        "X_test": X_test,
        "y_test": y_test,
        "probabilities": probabilities,
        "metrics": metrics,
        "report": classification_report(
            y_test, predictions, target_names=["No default", "Default"],
            output_dict=True, zero_division=0
        ),
    }


if not DATA_PATH.exists():
    st.error(
        f"Could not find {DATA_PATH.name}. Put hmeq.csv in the same folder "
        "as app.py, then restart the application."
    )
    st.stop()

try:
    with st.spinner("Loading HMEQ data and training the Logistic Regression model..."):
        results = train_and_evaluate(DATA_PATH.stat().st_mtime)
except Exception as exc:
    st.exception(exc)
    st.stop()

model = results["model"]
data = results["data"]
metrics = results["metrics"]


# ============================================================
# 3. SIDEBAR AND PROJECT SUMMARY
# ============================================================

st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Choose a page",
    [
        "Customer Prediction",
        "Model Training",
        "Model Evaluation",
        "Dataset Exploration",
    ],
)
st.sidebar.caption("Model: Logistic Regression")
st.sidebar.caption(f"Dataset records: {len(data):,}")
st.sidebar.caption(f"Model file: {MODEL_PATH.name}")


# ============================================================
# 4. CUSTOMER PREDICTION
# ============================================================

if page == "Customer Prediction":
    st.header("New Customer Default Risk Estimate")
    st.write(
        "Enter the customer's information using the same definitions and "
        "units as the HMEQ dataset. Numerical fields can be left blank if "
        "unknown; the trained preprocessing pipeline will impute them."
    )

    with st.form("customer_prediction_form"):
        st.subheader("Loan and property information")
        c1, c2, c3 = st.columns(3)

        with c1:
            loan = st.text_input("Loan amount — LOAN", placeholder="e.g. 25000")
        with c2:
            mortdue = st.text_input("Existing mortgage debt — MORTDUE", placeholder="e.g. 15000")
        with c3:
            value = st.text_input("Property value — VALUE", placeholder="e.g. 80000")

        c4, c5 = st.columns(2)
        with c4:
            reason_choice = st.selectbox(
                "Loan purpose — REASON",
                ["Not provided"] + CATEGORY_OPTIONS["REASON"],
            )
        with c5:
            job_choice = st.selectbox(
                "Employment category — JOB",
                ["Not provided"] + CATEGORY_OPTIONS["JOB"],
            )

        st.subheader("Employment and credit history")
        c6, c7, c8 = st.columns(3)
        with c6:
            yoj = st.text_input("Years at current job — YOJ", placeholder="e.g. 5")
            derog = st.text_input("Major derogatory reports — DEROG", placeholder="e.g. 0")
            delinq = st.text_input("Delinquent credit lines — DELINQ", placeholder="e.g. 1")
        with c7:
            clage = st.text_input("Oldest credit line age (months) — CLAGE", placeholder="e.g. 120")
            ninq = st.text_input("Recent credit inquiries — NINQ", placeholder="e.g. 2")
            clno = st.text_input("Number of credit lines — CLNO", placeholder="e.g. 8")
        with c8:
            debtinc = st.text_input("Debt-to-income ratio (%) — DEBTINC", placeholder="e.g. 30")

        submitted = st.form_submit_button(
            "Estimate default probability",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        def parse_optional_number(raw_value: str, field_name: str):
            raw_value = raw_value.strip()
            if raw_value == "":
                return np.nan
            try:
                number = float(raw_value)
            except ValueError:
                raise ValueError(f"{field_name}: enter a valid number or leave it blank.")
            if not np.isfinite(number) or number < 0:
                raise ValueError(f"{field_name}: enter a finite, non-negative number.")
            return number

        try:
            customer = pd.DataFrame([{
                "LOAN": parse_optional_number(loan, "LOAN"),
                "MORTDUE": parse_optional_number(mortdue, "MORTDUE"),
                "VALUE": parse_optional_number(value, "VALUE"),
                "REASON": np.nan if reason_choice == "Not provided" else reason_choice,
                "JOB": np.nan if job_choice == "Not provided" else job_choice,
                "YOJ": parse_optional_number(yoj, "YOJ"),
                "DEROG": parse_optional_number(derog, "DEROG"),
                "DELINQ": parse_optional_number(delinq, "DELINQ"),
                "CLAGE": parse_optional_number(clage, "CLAGE"),
                "NINQ": parse_optional_number(ninq, "NINQ"),
                "CLNO": parse_optional_number(clno, "CLNO"),
                "DEBTINC": parse_optional_number(debtinc, "DEBTINC"),
            }], columns=FEATURES)

            default_probability = float(model.predict_proba(customer)[0, 1])
            no_default_probability = 1.0 - default_probability
            predicted_class = int(default_probability >= 0.50)

            st.divider()
            st.subheader("Prediction result")
            m1, m2 = st.columns(2)
            m1.metric("Estimated probability of default", f"{default_probability:.2%}")
            m2.metric("Estimated probability of no default", f"{no_default_probability:.2%}")

            st.write("Default probability")
            st.progress(default_probability)

            if predicted_class == 1:
                st.warning(
                    "At the illustrative 0.50 threshold, the model classifies "
                    "this record as BAD = 1 (default class)."
                )
            else:
                st.success(
                    "At the illustrative 0.50 threshold, the model classifies "
                    "this record as BAD = 0 (no-default class)."
                )

            st.caption(
                "The 0.50 threshold is a default technical threshold, not a "
                "bank-approved lending policy. A probability estimate is not "
                "a certainty or a loan approval/rejection decision."
            )
            st.subheader("Submitted feature values")
            st.dataframe(customer, use_container_width=True)

        except ValueError as exc:
            st.error(str(exc))


# ============================================================
# 5. MODEL TRAINING PAGE
# ============================================================

elif page == "Model Training":
    st.header("How the Logistic Regression model was trained")

    st.markdown(
        """
        **Target:** `BAD`

        - `BAD = 0`: no default recorded.
        - `BAD = 1`: default recorded.

        **Input features:** the other 12 HMEQ columns.
        """
    )

    st.subheader("Training and testing split")
    train_count = len(results["X_train"])
    test_count = len(results["X_test"])
    a, b, c = st.columns(3)
    a.metric("All records", f"{len(data):,}")
    b.metric("Training records (80%)", f"{train_count:,}")
    c.metric("Testing records (20%)", f"{test_count:,}")

    st.subheader("Training code")
    st.code(
        """X = data[FEATURES]
y = data["BAD"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Fit preprocessing and Logistic Regression using training data.
model.fit(X_train, y_train)""",
        language="python",
    )

    st.success("The model.fit(X_train, y_train) training step has completed.")
    st.write(
        "Preprocessing is inside the Scikit-learn Pipeline. Therefore, "
        "the imputers, scaler, and one-hot encoder are fitted on training "
        "data and then applied consistently to test and new customer data."
    )
    st.write(f"Saved trained pipeline: `{MODEL_PATH.name}`")


# ============================================================
# 6. MODEL EVALUATION PAGE
# ============================================================

elif page == "Model Evaluation":
    st.header("Evaluation on the held-out test set")
    st.write(
        "The metrics below use test records that were not used to fit the model. "
        "Class predictions use a 0.50 probability threshold."
    )

    metric_columns = st.columns(3)
    for column, metric_name in zip(
        metric_columns,
        ["Accuracy", "Precision", "Recall"],
    ):
        column.metric(metric_name, f"{metrics[metric_name]:.2%}")

    metric_columns_2 = st.columns(3)
    for column, metric_name in zip(
        metric_columns_2,
        ["F1 Score", "ROC-AUC", "Brier Score"],
    ):
        column.metric(metric_name, f"{metrics[metric_name]:.4f}")

    test_predictions = (results["probabilities"] >= 0.50).astype(int)
    cm = confusion_matrix(results["y_test"], test_predictions, labels=[0, 1])

    st.subheader("Confusion matrix")
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Predicted no default", "Predicted default"],
        yticklabels=["Actual no default", "Actual default"],
        ax=ax,
    )
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Classification report")
    report_df = pd.DataFrame(results["report"]).T
    st.dataframe(report_df.round(3), use_container_width=True)

    st.caption(
        "ROC-AUC measures ranking/discrimination. Brier score measures "
        "probability prediction error (lower is better). Neither metric alone "
        "establishes that probabilities are calibrated for operational use."
    )


# ============================================================
# 7. DATASET EXPLORATION PAGE
# ============================================================

elif page == "Dataset Exploration":
    st.header("HMEQ dataset overview")

    default_count = int((data[TARGET] == 1).sum())
    no_default_count = int((data[TARGET] == 0).sum())

    a, b, c = st.columns(3)
    a.metric("Total records", f"{len(data):,}")
    b.metric("No default (BAD = 0)", f"{no_default_count:,}")
    c.metric("Default (BAD = 1)", f"{default_count:,}")

    st.subheader("Target distribution")
    target_chart = pd.DataFrame({
        "Outcome": ["No default (0)", "Default (1)"],
        "Customers": [no_default_count, default_count],
    }).set_index("Outcome")
    st.bar_chart(target_chart)

    st.subheader("Dataset sample")
    st.dataframe(data.head(10), use_container_width=True)

    st.subheader("Missing values by feature")
    missing_table = pd.DataFrame({
        "Missing records": data.isna().sum(),
        "Missing percentage": (data.isna().mean() * 100).round(2),
    })
    st.dataframe(missing_table, use_container_width=True)

    st.subheader("Feature definitions")
    definitions = {
        "LOAN": "Loan amount",
        "MORTDUE": "Existing mortgage debt",
        "VALUE": "Property value",
        "REASON": "Loan purpose (DebtCon or HomeImp)",
        "JOB": "Employment category",
        "YOJ": "Years at current job",
        "DEROG": "Major derogatory credit reports",
        "DELINQ": "Delinquent credit lines",
        "CLAGE": "Age of oldest credit line, in months",
        "NINQ": "Recent credit inquiries",
        "CLNO": "Number of credit lines",
        "DEBTINC": "Debt-to-income ratio",
        "BAD": "Target: 1 = default, 0 = no default",
    }
    st.dataframe(
        pd.DataFrame(
            [{"Feature": name, "Description": description}
             for name, description in definitions.items()]
        ),
        use_container_width=True,
    )


# ============================================================
# 8. FOOTER
# ============================================================

st.divider()
st.caption(
    "HMEQ Credit Default Prediction | Logistic Regression | "
    "Educational prototype — not for real-world lending decisions."
)
