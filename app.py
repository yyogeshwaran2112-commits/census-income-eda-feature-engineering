import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from pathlib import Path


# =====================================================
# 1. PROJECT PATHS AND PAGE CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "app_reference.csv"

MODEL_PATH = BASE_DIR / "models" / "income_prediction_pipeline.joblib"

FIGURE_DIR = BASE_DIR / "reports" / "figures"

st.set_page_config(
    page_title="Census Income Analytics",
    page_icon="📊",
    layout="wide"
)


# =====================================================
# 2. LOAD DATASET AND MODEL
# =====================================================

@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


# Check whether required files exist

if not DATA_PATH.exists():
    st.error("Reference dataset not found: data/app_reference.csv")
    st.stop()

if not MODEL_PATH.exists():
    st.error("Trained model not found: models/income_prediction_pipeline.joblib")
    st.stop()


df = load_dataset()
model = load_model()


# =====================================================
# 3. HELPER FUNCTIONS
# =====================================================

def create_features(data):
    """
    Recreates the engineered features used during training.
    """

    data = data.copy()

    # Age groups
    data["age_group"] = pd.cut(
        data["age"],
        bins=[0, 19, 29, 44, 59, 120],
        labels=[
            "Teenager",
            "Young Adult",
            "Adult",
            "Middle Aged",
            "Senior"
        ],
        include_lowest=True
    ).astype(object)

    # Capital features
    data["net_capital"] = (
        data["capital_gains"] - data["capital_losses"]
    )

    data["log_capital_gains"] = np.log1p(
        data["capital_gains"].clip(lower=0)
    )

    data["log_capital_losses"] = np.log1p(
        data["capital_losses"].clip(lower=0)
    )

    data["log_dividends_from_stocks"] = np.log1p(
        data["dividends_from_stocks"].clip(lower=0)
    )

    data["log_wage_per_hour"] = np.log1p(
        data["wage_per_hour"].clip(lower=0)
    )

    # Interaction features
    data["age_work_interaction"] = (
        data["age"] * data["weeks_worked_in_year"]
    )

    data["capital_gain_loss_interaction"] = (
        data["capital_gains"] * data["capital_losses"]
    )

    # Polynomial features
    data["poly_age^2"] = data["age"] ** 2

    data["poly_age weeks_worked_in_year"] = (
        data["age"] * data["weeks_worked_in_year"]
    )

    data["poly_weeks_worked_in_year^2"] = (
        data["weeks_worked_in_year"] ** 2
    )

    return data


def show_metric_cards():
    """
    Displays key dataset metrics.
    """

    total_records = len(df)

    income_counts = df["income"].value_counts()

    low_income = income_counts.get("- 50000", 0)
    high_income = income_counts.get("50000+", 0)

    high_income_percentage = (
        high_income / total_records * 100
        if total_records > 0 else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Reference Records",
        f"{total_records:,}"
    )

    col2.metric(
        "Features",
        len(df.columns)
    )

    col3.metric(
        "Above $50K",
        f"{high_income:,}"
    )

    col4.metric(
        "Above $50K %",
        f"{high_income_percentage:.2f}%"
    )


# =====================================================
# 4. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("📊 Census Income Analytics")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Data Exploration",
        "Visualizations",
        "Income Prediction"
    ]
)

st.sidebar.markdown("---")

st.sidebar.info(
    """
    **Project:** Census Income EDA & Feature Engineering

    **Dataset:** UCI Census-Income (KDD)

    **Model:** Logistic Regression

    **Application:** Streamlit
    """
)


# =====================================================
# 5. DASHBOARD PAGE
# =====================================================

if page == "Dashboard":

    st.title("📊 Census Income Analytics Dashboard")

    st.caption(
        "Dashboard summary and exploration are based on a "
        "reproducible 2,000-record sample of the Census-Income "
        "training dataset."
    )

    st.markdown(
        "Explore demographic patterns, income distributions, "
        "and machine learning insights."
    )

    st.markdown("---")

    show_metric_cards()

    st.markdown("---")

    st.subheader("Income Distribution")

    income_counts = df["income"].value_counts()

    col1, col2 = st.columns(2)

    with col1:

        fig, ax = plt.subplots()

        income_counts.plot(
            kind="bar",
            ax=ax
        )

        ax.set_title("Income Category Distribution")
        ax.set_xlabel("Income Category")
        ax.set_ylabel("Number of Records")

        plt.xticks(rotation=0)

        st.pyplot(fig)
        plt.close(fig)

    with col2:

        st.write("### Income Statistics")

        st.dataframe(
            income_counts.rename("Records"),
            width="stretch"
        )

        st.write(
            "The dataset contains two income categories: "
            "below or equal to $50,000 and above $50,000."
        )

    st.markdown("---")

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(10),
        width="stretch"
    )


# =====================================================
# 6. DATA EXPLORATION PAGE
# =====================================================

elif page == "Data Exploration":

    st.title("🔍 Data Exploration")

    st.write(
        "Explore the structure, statistics, and distributions "
        "of the Census-Income dataset."
    )

    st.markdown("---")

    # Dataset information

    st.subheader("Dataset Information")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Rows",
        f"{df.shape[0]:,}"
    )

    col2.metric(
        "Columns",
        df.shape[1]
    )

    col3.metric(
        "Missing Values",
        f"{df.isnull().sum().sum():,}"
    )

    # Data types

    st.subheader("Column Data Types")

    data_types = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values
    })

    st.dataframe(
        data_types,
        width="stretch"
    )

    # Statistical summary

    st.subheader("Statistical Summary")

    st.dataframe(
        df.describe(include="all").T,
        width="stretch"
    )

    # Feature selection

    st.subheader("Explore Individual Features")

    selected_feature = st.selectbox(
        "Select a feature",
        df.columns
    )

    if not pd.api.types.is_numeric_dtype(df[selected_feature]):

        st.write("### Category Distribution")

        st.dataframe(
            df[selected_feature]
            .value_counts()
            .head(20)
            .rename("Count"),
            width="stretch"
        )

    else:

        st.write("### Feature Statistics")

        st.write(
            df[selected_feature].describe()
        )

        fig, ax = plt.subplots()

        ax.hist(
            df[selected_feature].dropna(),
            bins=30
        )

        ax.set_title(
            f"Distribution of {selected_feature}"
        )

        ax.set_xlabel(selected_feature)
        ax.set_ylabel("Frequency")

        st.pyplot(fig)
        plt.close(fig)


# =====================================================
# 7. VISUALIZATIONS PAGE
# =====================================================

elif page == "Visualizations":

    st.title("📈 Exploratory Data Visualizations")

    st.write(
        "Visual analysis of demographic, financial, "
        "and employment-related features."
    )

    st.markdown("---")

    figures = {
        "Income Distribution": "income_distribution.png",
        "Age Distribution": "age_distribution.png",
        "Wage Per Hour": "wage_per_hour_distribution.png",
        "Capital Gains": "capital_gains_distribution.png",
        "Capital Losses": "capital_losses_distribution.png",
        "Dividends From Stocks": "dividends_from_stocks_distribution.png",
        "Weeks Worked Per Year": "weeks_worked_in_year_distribution.png",
        "Education": "education_distribution.png",
        "Marital Status": "marital_status_distribution.png",
        "Sex": "sex_distribution.png",
        "Race": "race_distribution.png",
        "Class of Worker": "class_of_worker_distribution.png",
        "Correlation Heatmap": "correlation_heatmap.png",
        "Confusion Matrix": "confusion_matrix.png"
    }

    selected_visualization = st.selectbox(
        "Choose a visualization",
        list(figures.keys())
    )

    image_path = FIGURE_DIR / figures[selected_visualization]

    if image_path.exists():

        st.subheader(selected_visualization)

        st.image(
            str(image_path),
            width="stretch"
        )

    else:

        st.warning(
            f"Visualization not found: {figures[selected_visualization]}"
        )


# =====================================================
# 8. INCOME PREDICTION PAGE
# =====================================================

elif page == "Income Prediction":

    st.title("🤖 Income Prediction")

    st.write(
        "Use the trained machine learning model to estimate "
        "an individual's income category."
    )

    st.markdown("---")

    prediction_type = st.radio(
        "Choose prediction type",
        [
            "Individual Prediction",
            "Batch Prediction"
        ],
        horizontal=True
    )

    # -------------------------------------------------
    # INDIVIDUAL PREDICTION
    # -------------------------------------------------

    if prediction_type == "Individual Prediction":

        st.subheader("Enter Individual Details")

        st.info(
            "Fields not shown in this form retain values from "
            "a reference training record. The model uses all "
            "required features for prediction."
        )

        # Create a default record from the reference dataset

        input_data = df.drop(
            columns=["income", "instance_weight"],
            errors="ignore"
        ).iloc[[0]].copy()

        col1, col2 = st.columns(2)

        with col1:

            st.write("### Personal Information")

            age = st.number_input(
                "Age",
                min_value=17,
                max_value=90,
                value=35
            )

            education = st.selectbox(
                "Education",
                sorted(
                    df["education"].dropna().unique().tolist()
                )
            )

            sex = st.selectbox(
                "Sex",
                sorted(
                    df["sex"].dropna().unique().tolist()
                )
            )

            marital_status = st.selectbox(
                "Marital Status",
                sorted(
                    df["marital_status"]
                    .dropna()
                    .unique()
                    .tolist()
                )
            )

            class_of_worker = st.selectbox(
                "Class of Worker",
                sorted(
                    df["class_of_worker"]
                    .dropna()
                    .unique()
                    .tolist()
                )
            )

        with col2:

            st.write("### Financial Information")

            wage_per_hour = st.number_input(
                "Wage Per Hour",
                min_value=0,
                max_value=10000,
                value=500
            )

            capital_gains = st.number_input(
                "Capital Gains",
                min_value=0,
                max_value=100000,
                value=0
            )

            capital_losses = st.number_input(
                "Capital Losses",
                min_value=0,
                max_value=100000,
                value=0
            )

            dividends = st.number_input(
                "Dividends From Stocks",
                min_value=0,
                max_value=100000,
                value=0
            )

            weeks_worked = st.number_input(
                "Weeks Worked Per Year",
                min_value=0,
                max_value=52,
                value=40
            )

        # Update selected values

        input_data["age"] = age
        input_data["education"] = education
        input_data["sex"] = sex
        input_data["marital_status"] = marital_status
        input_data["class_of_worker"] = class_of_worker

        input_data["wage_per_hour"] = wage_per_hour
        input_data["capital_gains"] = capital_gains
        input_data["capital_losses"] = capital_losses

        input_data["dividends_from_stocks"] = dividends
        input_data["weeks_worked_in_year"] = weeks_worked

        # Recreate engineered features

        input_data = create_features(input_data)

        st.markdown("---")

        if st.button(
            "Predict Income",
            type="primary",
            width="stretch"
        ):

            try:

                expected_features = list(
                    model.feature_names_in_
                )

                input_data = input_data.reindex(
                    columns=expected_features
                )

                prediction = model.predict(input_data)[0]

                st.subheader("Prediction Result")

                if str(prediction).strip() == "50000+":

                    st.success(
                        "Predicted Income Category: Above $50,000"
                    )

                else:

                    st.info(
                        "Predicted Income Category: $50,000 or Below"
                    )

                if hasattr(model, "predict_proba"):

                    probabilities = model.predict_proba(
                        input_data
                    )[0]

                    probability_df = pd.DataFrame({
                        "Income Category": model.classes_,
                        "Probability (%)": probabilities * 100
                    })

                    st.write("### Prediction Probabilities")

                    st.dataframe(
                        probability_df,
                        width="stretch"
                    )

            except Exception as error:

                st.error(
                    f"Prediction failed: {error}"
                )

    # -------------------------------------------------
    # BATCH PREDICTION
    # -------------------------------------------------

    else:

        st.subheader("Batch Income Prediction")

        st.write(
            "Upload a CSV file containing the engineered "
            "model input features."
        )

        uploaded_file = st.file_uploader(
            "Upload CSV File",
            type=["csv"]
        )

        st.warning(
            "The uploaded CSV must contain the same 51 "
            "predictor columns used during model training. "
            "Do not include the income target or instance_weight."
        )

        if uploaded_file is not None:

            try:

                uploaded_data = pd.read_csv(uploaded_file)

                st.write("### Uploaded Data Preview")

                st.dataframe(
                    uploaded_data.head(),
                    width="stretch"
                )

                expected_features = list(
                    model.feature_names_in_
                )

                missing_columns = [
                    column
                    for column in expected_features
                    if column not in uploaded_data.columns
                ]

                if missing_columns:

                    st.error(
                        "Missing required columns: "
                        + ", ".join(missing_columns)
                    )

                else:

                    if st.button(
                        "Predict All Records",
                        type="primary",
                        width="stretch"
                    ):

                        prediction_input = uploaded_data[
                            expected_features
                        ]

                        predictions = model.predict(
                            prediction_input
                        )

                        results = uploaded_data.copy()

                        results["Predicted Income"] = predictions

                        if hasattr(model, "predict_proba"):

                            probabilities = model.predict_proba(
                                prediction_input
                            )

                            results["Prediction Confidence (%)"] = (
                                probabilities.max(axis=1) * 100
                            ).round(2)

                        st.success(
                            "Batch prediction completed successfully!"
                        )

                        st.write("### Prediction Results")

                        st.dataframe(
                            results,
                            width="stretch"
                        )

                        csv = results.to_csv(
                            index=False
                        ).encode("utf-8")

                        st.download_button(
                            label="Download Predictions CSV",
                            data=csv,
                            file_name="income_predictions.csv",
                            mime="text/csv",
                            width="stretch"
                        )

            except Exception as error:

                st.error(
                    f"Unable to process uploaded file: {error}"
                )


# =====================================================
# 9. FOOTER
# =====================================================

st.sidebar.markdown("---")

st.sidebar.caption(
    "Census Income EDA & Feature Engineering"
)

st.sidebar.caption(
    "Built with Python, Pandas, Scikit-learn and Streamlit"
)