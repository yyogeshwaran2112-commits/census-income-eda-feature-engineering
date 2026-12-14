import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
FIGURE_DIR = BASE_DIR / "reports" / "figures"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD DATA
# ==========================================

def load_data():

    print("\nLoading feature-engineered datasets...")

    train_df = pd.read_csv(
        DATA_DIR / "feature_engineered_train.csv"
    )

    test_df = pd.read_csv(
        DATA_DIR / "feature_engineered_test.csv"
    )

    print("Training shape:", train_df.shape)
    print("Testing shape:", test_df.shape)

    return train_df, test_df


# ==========================================
# 3. PREPARE FEATURES AND TARGET
# ==========================================

def prepare_data(train_df, test_df):

    target_column = "income"

    excluded_columns = [
        "income",
        "instance_weight"
    ]

    X_train = train_df.drop(
        columns=excluded_columns
    )

    y_train = train_df[target_column]

    X_test = test_df.drop(
        columns=excluded_columns
    )

    y_test = test_df[target_column]

    # Identify numerical and categorical columns
    numerical_columns = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X_train.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    print("\nNumerical features:", len(numerical_columns))
    print("Categorical features:", len(categorical_columns))

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        numerical_columns,
        categorical_columns
    )


# ==========================================
# 4. BUILD PREPROCESSING PIPELINE
# ==========================================

def build_pipeline(numerical_columns, categorical_columns):

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore")
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                numerical_columns
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_columns
            )
        ]
    )

    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    solver="liblinear"
                )
            )
        ]
    )

    return model_pipeline


# ==========================================
# 5. MODEL EVALUATION
# ==========================================

def evaluate_model(model, X_test, y_test):

    print("\nMODEL EVALUATION")
    print("=" * 50)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        pos_label="50000+",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        pos_label="50000+",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        pos_label="50000+",
        zero_division=0
    )

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    # Confusion matrix
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=["- 50000", "50000+"]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Below 50K", "50K+"]
    )

    display.plot(cmap="Blues")

    plt.title("Income Prediction Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "confusion_matrix.png",
        dpi=300
    )

    plt.close()

    return accuracy, precision, recall, f1


# ==========================================
# 6. MAIN FUNCTION
# ==========================================

def main():

    print("=" * 55)
    print("AUTOMATED PREPROCESSING PIPELINE")
    print("=" * 55)

    # Load datasets
    train_df, test_df = load_data()

    # Prepare features
    (
        X_train,
        X_test,
        y_train,
        y_test,
        numerical_columns,
        categorical_columns
    ) = prepare_data(train_df, test_df)

    # Build pipeline
    model = build_pipeline(
        numerical_columns,
        categorical_columns
    )

    # Train model
    print("\nTraining Logistic Regression model...")

    model.fit(
        X_train,
        y_train
    )

    print("Model training completed!")

    # Evaluate model
    evaluate_model(
        model,
        X_test,
        y_test
    )

    # Save trained pipeline
    model_path = MODEL_DIR / "income_prediction_pipeline.joblib"

    joblib.dump(
        model,
        model_path
    )

    print("\nModel saved successfully!")
    print("Model location:", model_path)

    print("\nPIPELINE EXECUTION COMPLETED!")


# ==========================================
# 7. EXECUTION
# ==========================================

if __name__ == "__main__":
    main()
