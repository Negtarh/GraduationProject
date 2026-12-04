
import os
import streamlit as st
import streamlit_option_menu
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import shap

from catboost import CatBoostClassifier
from streamlit_option_menu import option_menu

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Telecom Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# 2. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

[data-testid="stMetric"] {
    background-color: #1e293b;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #334155;
}

[data-testid="stMetricLabel"] {
    color: #cbd5e1;
}

[data-testid="stMetricValue"] {
    color: white;
}

h1, h2, h3 {
    font-weight: 650;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# 3. SESSION STATE
# =====================================================

if "data" not in st.session_state:
    st.session_state.data = None

if "results" not in st.session_state:
    st.session_state.results = None

if "model" not in st.session_state:
    st.session_state.model = None

# =====================================================
# 4. LOAD CATBOOST MODEL
# =====================================================

MODEL_PATH = "models/catboost_model.cbm"

@st.cache_resource
def load_model():

    model = CatBoostClassifier()
    model.load_model(MODEL_PATH)

    return model


if os.path.exists(MODEL_PATH):

    try:
        st.session_state.model = load_model()

    except Exception as e:
        st.session_state.model = None
        st.sidebar.error(f"Model loading error: {e}")

# =====================================================
# 5. SIDEBAR NAVIGATION
# =====================================================

with st.sidebar:

    st.title("📊 TELECOM AI")

    st.caption("Customer Churn Prediction System")

    st.divider()

    selected = option_menu(
        menu_title="MAIN MENU",

        options=[
            "Dashboard",
            "Data Analysis",
            "Customer Prediction",
            "Model Evaluation",
            "SHAP Explanation"
        ],

        icons=[
            "speedometer2",
            "bar-chart-line",
            "people",
            "graph-up",
            "diagram-3"
        ],

        menu_icon="cast",

        default_index=0,

        styles={
            "container": {
                "padding": "5px",
                "background-color": "transparent"
            },

            "icon": {
                "color": "#94a3b8",
                "font-size": "18px"
            },

            "nav-link": {
                "font-size": "15px",
                "text-align": "left",
                "margin": "5px",
                "padding": "12px",
                "border-radius": "8px"
            },

            "nav-link-selected": {
                "background-color": "#2563eb",
                "color": "white"
            }
        }
    )

    st.divider()

    if st.session_state.model is not None:
        st.success("CatBoost Model: Loaded")
    else:
        st.warning("CatBoost Model: Not Available")

    st.caption("Graduation Project | 2026")

# =====================================================
# 6. HELPER FUNCTIONS
# =====================================================

def get_churn_column(df):

    for col in ["Churn", "churn", "Exited", "Target"]:
        if col in df.columns:
            return col

    return None


def prepare_prediction_data(df, model):

    feature_columns = list(model.feature_names_)

    missing = [
        col for col in feature_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing model features: {missing}"
        )

    X = df[feature_columns].copy()

    return X


def predict_customers(df, model):

    X = prepare_prediction_data(df, model)

    probabilities = model.predict_proba(X)

    predictions = model.predict(X).ravel()

    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError(
            "Model must use class 1 for churn."
        )

    churn_index = classes.index(1)

    results = df.copy()

    results["Prediction"] = predictions

    results["Churn_Probability"] = (
        probabilities[:, churn_index]
    )

    results["Prediction_Label"] = np.where(
        predictions == 1,
        "Churn",
        "Not Churn"
    )

    results["Risk_Level"] = pd.cut(
        results["Churn_Probability"],
        bins=[-0.001, 0.3, 0.7, 1.0],
        labels=[
            "Low Risk",
            "Medium Risk",
            "High Risk"
        ]
    )

    return results


# =====================================================
# 7. DASHBOARD
# =====================================================

if selected == "Dashboard":

    st.title("Telecom Customer Churn Dashboard")

    st.caption(
        "Overview of customer data and churn prediction"
    )

    df = st.session_state.data
    results = st.session_state.results

    if df is None:

        st.info(
            "Please upload a customer CSV file "
            "in the Data Analysis section."
        )

        st.subheader("System Features")

        col1, col2, col3 = st.columns(3)

        col1.info(
            "**Data Analysis**\n\n"
            "Explore and visualize customer data."
        )

        col2.info(
            "**CatBoost Prediction**\n\n"
            "Predict customer churn probability."
        )

        col3.info(
            "**SHAP Explanation**\n\n"
            "Understand model predictions."
        )

    else:

        total = len(df)

        churn_col = get_churn_column(df)

        if churn_col:

            churn_count = (
                df[churn_col]
                .astype(str)
                .str.lower()
                .isin(["yes", "1", "true"])
                .sum()
            )

            churn_rate = churn_count / total * 100

        else:

            churn_count = 0
            churn_rate = 0

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Customers",
            f"{total:,}"
        )

        col2.metric(
            "Features",
            len(df.columns)
        )

        col3.metric(
            "Actual Churn",
            f"{churn_count:,}"
        )

        col4.metric(
            "Churn Rate",
            f"{churn_rate:.2f}%"
        )

        st.divider()

        left, right = st.columns(2)

        with left:

            st.subheader("Customer Data")

            st.dataframe(
                df.head(10),
                use_container_width=True
            )

        with right:

            st.subheader("Data Information")

            info = pd.DataFrame({
                "Data Type": df.dtypes.astype(str),
                "Missing Values": df.isnull().sum(),
                "Unique Values": df.nunique()
            })

            st.dataframe(
                info,
                use_container_width=True
            )

        if results is not None:

            st.divider()

            st.subheader("Prediction Overview")

            churn_predictions = (
                results["Prediction"] == 1
            ).sum()

            retained_predictions = (
                results["Prediction"] == 0
            ).sum()

            c1, c2 = st.columns(2)

            c1.metric(
                "Predicted Churn",
                int(churn_predictions)
            )

            c2.metric(
                "Predicted Retention",
                int(retained_predictions)
            )

# =====================================================
# 8. DATA ANALYSIS
# =====================================================

elif selected == "Data Analysis":

    st.title("Data Analysis")

    st.write(
        "Upload and explore telecom customer data."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV Dataset",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            df = pd.read_csv(uploaded_file)

            st.session_state.data = df
            st.session_state.results = None

            st.success("Dataset uploaded successfully!")

        except Exception as e:

            st.error(f"CSV Error: {e}")

    df = st.session_state.data

    if df is not None:

        st.divider()

        st.subheader("Dataset Preview")

        st.dataframe(
            df,
            use_container_width=True
        )

        st.subheader("Descriptive Statistics")

        st.dataframe(
            df.describe(include="all").T,
            use_container_width=True
        )

        st.divider()

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Missing Values")

            missing = (
                df.isnull()
                .sum()
                .reset_index()
            )

            missing.columns = [
                "Feature",
                "Missing Values"
            ]

            fig = px.bar(
                missing,
                x="Feature",
                y="Missing Values",
                title="Missing Value Distribution"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with col2:

            st.subheader("Feature Distribution")

            numeric_cols = (
                df.select_dtypes(include=np.number)
                .columns.tolist()
            )

            if numeric_cols:

                selected_feature = st.selectbox(
                    "Select Feature",
                    numeric_cols
                )

                fig = px.histogram(
                    df,
                    x=selected_feature,
                    title=f"Distribution of {selected_feature}"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

        st.subheader("Correlation Matrix")

        numeric_df = df.select_dtypes(
            include=np.number
        )

        if len(numeric_df.columns) >= 2:

            corr = numeric_df.corr()

            fig = px.imshow(
                corr,
                text_auto=".2f",
                aspect="auto",
                color_continuous_scale="RdBu_r",
                title="Feature Correlation Matrix"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        churn_col = get_churn_column(df)

        if churn_col:

            st.subheader("Customer Churn Distribution")

            churn_counts = (
                df[churn_col]
                .astype(str)
                .value_counts()
                .reset_index()
            )

            churn_counts.columns = [
                "Churn Status",
                "Count"
            ]

            fig = px.pie(
                churn_counts,
                names="Churn Status",
                values="Count",
                hole=0.45
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

# =====================================================
# 9. CUSTOMER PREDICTION
# =====================================================

elif selected == "Customer Prediction":

    st.title("Customer Churn Prediction")

    st.write(
        "Upload customer information and predict "
        "the probability of churn using CatBoost."
    )

    df = st.session_state.data
    model = st.session_state.model

    if df is None:

        st.warning(
            "Please upload a CSV dataset first."
        )

    elif model is None:

        st.error(
            "CatBoost model is not available. "
            "Please train and upload the model."
        )

    else:

        st.info(
            f"Model features: {len(model.feature_names_)}"
        )

        if st.button(
            "Run Prediction",
            type="primary",
            use_container_width=True
        ):

            try:

                results = predict_customers(
                    df,
                    model
                )

                st.session_state.results = results

                st.success("Prediction completed!")

            except Exception as e:

                st.error(str(e))

        results = st.session_state.results

        if results is not None:

            st.divider()

            churn_count = (
                results["Prediction"] == 1
            ).sum()

            retained_count = (
                results["Prediction"] == 0
            ).sum()

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Customers",
                len(results)
            )

            col2.metric(
                "Predicted Churn",
                int(churn_count)
            )

            col3.metric(
                "Predicted Retention",
                int(retained_count)
            )

            st.subheader("Prediction Results")

            st.dataframe(
                results,
                use_container_width=True
            )

            csv = results.to_csv(
                index=False
            ).encode("utf-8-sig")

            st.download_button(
                "Download Prediction Results",
                data=csv,
                file_name="churn_predictions.csv",
                mime="text/csv"
            )

# =====================================================
# 10. MODEL EVALUATION
# =====================================================

elif selected == "Model Evaluation":

    st.title("Model Evaluation")

    results = st.session_state.results

    if results is None:

        st.info(
            "Run customer prediction first."
        )

    else:

        churn_col = get_churn_column(
            st.session_state.data
        )

        if churn_col is None:

            st.warning(
                "Actual Churn labels are not available. "
                "Upload a dataset containing Churn "
                "to calculate evaluation metrics."
            )

        else:

            y_true = (
                st.session_state.data[churn_col]
                .astype(str)
                .str.lower()
                .map({
                    "yes": 1,
                    "no": 0,
                    "1": 1,
                    "0": 0,
                    "true": 1,
                    "false": 0
                })
            )

            if y_true.isnull().any():

                st.error(
                    "Churn labels must be encoded "
                    "as Yes/No or 1/0."
                )

            else:

                from sklearn.metrics import (
                    accuracy_score,
                    precision_score,
                    recall_score,
                    f1_score,
                    roc_auc_score,
                    confusion_matrix
                )

                y_pred = results["Prediction"]

                y_prob = results["Churn_Probability"]

                col1, col2, col3, col4, col5 = st.columns(5)

                col1.metric(
                    "Accuracy",
                    f"{accuracy_score(y_true, y_pred):.3f}"
                )

                col2.metric(
                    "Precision",
                    f"{precision_score(y_true, y_pred, zero_division=0):.3f}"
                )

                col3.metric(
                    "Recall",
                    f"{recall_score(y_true, y_pred, zero_division=0):.3f}"
                )

                col4.metric(
                    "F1-score",
                    f"{f1_score(y_true, y_pred, zero_division=0):.3f}"
                )

                col5.metric(
                    "ROC-AUC",
                    f"{roc_auc_score(y_true, y_prob):.3f}"
                )

                st.subheader("Confusion Matrix")

                cm = confusion_matrix(
                    y_true,
                    y_pred,
                    labels=[0, 1]
                )

                fig = px.imshow(
                    cm,
                    text_auto=True,
                    x=["Not Churn", "Churn"],
                    y=["Not Churn", "Churn"],
                    color_continuous_scale="Blues",
                    title="Confusion Matrix"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

# =====================================================
# 11. SHAP EXPLANATION
# =====================================================

elif selected == "SHAP Explanation":

    st.title("SHAP Model Explanation")

    model = st.session_state.model
    df = st.session_state.data
    results = st.session_state.results

    if model is None or df is None:

        st.warning(
            "Upload data and load a trained CatBoost model first."
        )

    else:

        try:

            X = prepare_prediction_data(
                df,
                model
            )

            st.subheader("Feature Importance")

            importance = pd.DataFrame({
                "Feature": model.feature_names_,
                "Importance": model.feature_importances_
            }).sort_values(
                "Importance",
                ascending=True
            )

            fig = px.bar(
                importance,
                x="Importance",
                y="Feature",
                orientation="h",
                title="CatBoost Feature Importance"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.divider()

            st.subheader("SHAP Summary Plot")

            if st.button("Calculate SHAP Values"):

                with st.spinner("Calculating SHAP values..."):

                    sample = X.sample(
                        min(500, len(X)),
                        random_state=42
                    )

                    explainer = shap.TreeExplainer(model)

                    shap_values = explainer(sample)

                    # Select positive-class SHAP values
                    if shap_values.values.ndim == 3:

                        classes = list(model.classes_)

                        if 1 not in classes:
                            raise ValueError(
                                "Positive class 1 not found."
                            )

                        shap_values = shap_values[
                            :, :, classes.index(1)
                        ]

                    fig, ax = plt.subplots(
                        figsize=(10, 6)
                    )

                    shap.plots.beeswarm(
                        shap_values,
                        show=False
                    )

                    st.pyplot(fig)

                    plt.close(fig)

                    st.success(
                        "SHAP analysis completed."
                    )

        except Exception as e:

            st.error(f"SHAP Error: {e}")

# =====================================================
# 12. FOOTER
# =====================================================

st.divider()

st.caption(
    "Telecom Customer Churn Prediction | "
    "CatBoost & SHAP | Graduation Project"
)
