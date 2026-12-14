import streamlit as st
import pandas as pd
import joblib

from pathlib import Path
import matplotlib.pyplot as plt


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
FIGURE_DIR = BASE_DIR / "reports" / "figures"

MODEL_PATH = MODEL_DIR / "income_prediction_pipeline.joblib"

st.set_page_config(
    page_title="Census Income Analytics",
    page_icon="📊",
    layout="wide"
)


# ==========================================
# 2. LOAD DATA AND MODEL
# ==========================================

@st.cache_data
def load_dataset():

    return pd.read_csv(
        DATA_DIR / "feature_engineered_train.csv"
    )


@st.cache_resource
def load_model():

    return joblib.load(MODEL_PATH)


df = load_dataset()
model = load_model()


# ==========================================
# 3. SIDEBAR
# ==========================================

st.sidebar.title("📊 Income Analytics")

page = st.sidebar.radio(
    "Navigate",
    [
        "Dashboard",
        "Data Exploration",
        "Visualizations",
        "Income Prediction"
    ]
)

st.sidebar.markdown("---")

st.sidebar.info(
    "Census Income Analysis\n\n"
    "Exploratory Data Analysis, "
    "Feature Engineering and Machine Learning."
)


# ==========================================
# 4. DASHBOARD PAGE
# ==========================================

if page == "Dashboard":

    st.title("📊 Census Income Analytics Dashboard")

    st.write(
        "An interactive machine learning dashboard "
        "for exploring census income data and predicting "
        "income categories."
    )

    st.markdown("---")

    total_records = len(df)

    total_features = len(df.columns) - 1

    high_income = (
        df["income"].astype(str).str.strip() == "50000+"
    ).sum()

    low_income = (
        df["income"].astype(str).str.strip() == "- 50000"
    ).sum()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Records",
        f"{total_records:,}"
    )

    col2.metric(
        "Total Features",
        total_features
    )

    col3.metric(
        "Below $50K",
        f"{low_income:,}"
    )

    col4.metric(
        "Above $50K",
        f"{high_income:,}"
    )

    st.markdown("---")

    st.subheader("Income Distribution")

    income_counts = df["income"].value_counts()

    fig, ax = plt.subplots()

    income_counts.plot(
        kind="bar",
        ax=ax
    )

    ax.set_xlabel("Income Category")
    ax.set_ylabel("Number of Records")
    ax.set_title("Income Distribution")

    st.pyplot(fig)

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(10),
        width="stretch"
    )


# ==========================================
# 5. DATA EXPLORATION PAGE
# ==========================================

elif page == "Data Exploration":

    st.title("🔍 Data Exploration")

    st.subheader("Dataset Information")

    col1, col2 = st.columns(2)

    with col1:

        st.write("Dataset Shape")

        st.write(df.shape)

    with col2:

        st.write("Missing Values")

        st.write(int(df.isnull().sum().sum()))

    st.markdown("---")

    st.subheader("Statistical Summary")

    st.dataframe(
        df.describe(),
        width="stretch"
    )

    st.subheader("Select a Feature")

    selected_feature = st.selectbox(
        "Choose a column",
        df.columns
    )

    st.write(
        df[selected_feature].value_counts().head(20)
        if df[selected_feature].dtype == "object"
        else df[selected_feature].describe()
    )


# ==========================================
# 6. VISUALIZATIONS PAGE
# ==========================================

elif page == "Visualizations":

    st.title("📈 Exploratory Data Analysis")

    image_files = {
        "Income Distribution": "income_distribution.png",
        "Age Distribution": "age_distribution.png",
        "Wage Distribution": "wage_per_hour_distribution.png",
        "Capital Gains": "capital_gains_distribution.png",
        "Capital Losses": "capital_losses_distribution.png",
        "Dividends": "dividends_from_stocks_distribution.png",
        "Weeks Worked": "weeks_worked_in_year_distribution.png",
        "Education": "education_distribution.png",
        "Marital Status": "marital_status_distribution.png",
        "Gender": "sex_distribution.png",
        "Race": "race_distribution.png",
        "Class of Worker": "class_of_worker_distribution.png",
        "Correlation Heatmap": "correlation_heatmap.png",
        "Confusion Matrix": "confusion_matrix.png"
    }

    selected_graph = st.selectbox(
        "Select Visualization",
        list(image_files.keys())
    )

    image_path = FIGURE_DIR / image_files[selected_graph]

    if image_path.exists():

        st.image(
            str(image_path),
            caption=selected_graph,
            width="stretch"
        )

    else:

        st.warning(
            "Visualization not found. "
            "Run the corresponding Python script first."
        )


# ==========================================
# 7. INCOME PREDICTION PAGE
# ==========================================

elif page == "Income Prediction":

    st.title("🤖 Income Prediction")

    st.write(
        "Enter an individual's census information "
        "to predict their income category."
    )

    st.info(
        "The model was trained using the Census Income "
        "dataset and its engineered features."
    )

    st.subheader("Individual Prediction")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            age = st.number_input(
                "Age",
                min_value=0,
                max_value=100,
                value=30
            )

            education = st.selectbox(
                "Education",
                sorted(df["education"].dropna().unique())
            )

            sex = st.selectbox(
                "Sex",
                sorted(df["sex"].dropna().unique())
            )

            marital_status = st.selectbox(
                "Marital Status",
                sorted(df["marital_status"].dropna().unique())
            )

            class_of_worker = st.selectbox(
                "Class of Worker",
                sorted(df["class_of_worker"].dropna().unique())
            )

            wage_per_hour = st.number_input(
                "Wage Per Hour",
                min_value=0.0,
                value=0.0
            )

        with col2:

            capital_gains = st.number_input(
                "Capital Gains",
                min_value=0,
                value=0
            )

            capital_losses = st.number_input(
                "Capital Losses",
                min_value=0,
                value=0
            )

            dividends = st.number_input(
                "Dividends From Stocks",
                min_value=0,
                value=0
            )

            weeks_worked = st.number_input(
                "Weeks Worked in Year",
                min_value=0,
                max_value=52,
                value=40
            )

            industry = st.selectbox(
                "Major Industry",
                sorted(df["major_industry_code"].dropna().unique())
            )

            occupation = st.selectbox(
                "Major Occupation",
                sorted(df["major_occupation_code"].dropna().unique())
            )

        submitted = st.form_submit_button(
            "Predict Income"
        )

    if submitted:

        # Start with valid default values from training data.
        input_data = df.drop(
            columns=["income", "instance_weight"]
        ).mode().iloc[[0]].copy()

        # Replace values supplied by the user.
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
        input_data["major_industry_code"] = industry
        input_data["major_occupation_code"] = occupation

        # Recreate engineered features.
        input_data["age_group"] = pd.cut(
            input_data["age"],
            bins=[-1, 17, 35, 50, 65, 100],
            labels=[
                "Teenager",
                "Young Adult",
                "Adult",
                "Middle Aged",
                "Senior"
            ]
        ).astype(object)

        input_data["net_capital"] = (
            input_data["capital_gains"]
            - input_data["capital_losses"]
        )

        import numpy as np

        input_data["log_capital_gains"] = np.log1p(
            input_data["capital_gains"].clip(lower=0)
        )

        input_data["log_capital_losses"] = np.log1p(
            input_data["capital_losses"].clip(lower=0)
        )

        input_data["log_dividends_from_stocks"] = np.log1p(
            input_data["dividends_from_stocks"].clip(lower=0)
        )

        input_data["log_wage_per_hour"] = np.log1p(
            input_data["wage_per_hour"].clip(lower=0)
        )

        input_data["age_work_interaction"] = (
            input_data["age"]
            * input_data["weeks_worked_in_year"]
        )

        input_data["capital_gain_loss_interaction"] = (
            input_data["capital_gains"]
            * input_data["capital_losses"]
        )

        input_data["poly_age^2"] = input_data["age"] ** 2

        input_data["poly_age weeks_worked_in_year"] = (
            input_data["age"]
            * input_data["weeks_worked_in_year"]
        )

        input_data["poly_weeks_worked_in_year^2"] = (
            input_data["weeks_worked_in_year"] ** 2
        )

        # Predict.
        prediction = model.predict(input_data)[0]

        st.markdown("---")

        st.subheader("Prediction Result")

        if prediction == "50000+":

            st.success(
                "Predicted Income Category: Above $50,000"
            )

        else:

            st.success(
                "Predicted Income Category: Below or Equal to $50,000"
            )

    st.markdown("---")

    st.subheader("Batch Prediction")

    uploaded_file = st.file_uploader(
        "Upload a CSV file containing feature-engineered records",
        type=["csv"]
    )

    if uploaded_file is not None:

        batch_df = pd.read_csv(uploaded_file)

        required_columns = model.feature_names_in_

        if set(required_columns).issubset(batch_df.columns):

            batch_predictions = model.predict(
                batch_df[list(required_columns)]
            )

            batch_df["Predicted Income"] = batch_predictions

            st.dataframe(
                batch_df,
                use_container_width=True
            )

            csv = batch_df.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download Predictions",
                data=csv,
                file_name="income_predictions.csv",
                mime="text/csv"
            )

        else:

            st.error(
                "The uploaded CSV does not contain all required "
                "feature columns. Upload a feature-engineered "
                "dataset without the income target."
            )


# ==========================================
# 8. FOOTER
# ==========================================

st.sidebar.markdown("---")

st.sidebar.caption(
    "Built with Python, Pandas, Scikit-learn and Streamlit."
)
