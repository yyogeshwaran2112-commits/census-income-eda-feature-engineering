import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.preprocessing import PolynomialFeatures

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"


# ==========================================
# 2. CREATE AGE GROUPS
# ==========================================

def create_age_groups(df):

    bins = [-1, 17, 35, 50, 65, 100]
    labels = [
        "Teenager",
        "Young Adult",
        "Adult",
        "Middle Aged",
        "Senior"
    ]

    df["age_group"] = pd.cut(
        df["age"],
        bins=bins,
        labels=labels
    )

    return df


# ==========================================
# 3. CREATE FINANCIAL FEATURES
# ==========================================

def create_financial_features(df):

    # Net capital after losses
    df["net_capital"] = (
        df["capital_gains"] - df["capital_losses"]
    )

    # Log transformation for skewed financial features
    financial_columns = [
        "capital_gains",
        "capital_losses",
        "dividends_from_stocks",
        "wage_per_hour"
    ]

    for column in financial_columns:

        df[f"log_{column}"] = np.log1p(
            df[column].clip(lower=0)
        )

    return df


# ==========================================
# 4. CREATE INTERACTION FEATURES
# ==========================================

def create_interaction_features(df):

    # Interaction between age and working weeks
    df["age_work_interaction"] = (
        df["age"] * df["weeks_worked_in_year"]
    )

    # Interaction between capital gains and losses
    df["capital_gain_loss_interaction"] = (
        df["capital_gains"] * df["capital_losses"]
    )

    return df


# ==========================================
# 5. CREATE POLYNOMIAL FEATURES
# ==========================================

def create_polynomial_features(df):

    polynomial_columns = [
        "age",
        "weeks_worked_in_year"
    ]

    poly = PolynomialFeatures(
        degree=2,
        include_bias=False
    )

    polynomial_data = poly.fit_transform(
        df[polynomial_columns]
    )

    feature_names = poly.get_feature_names_out(
        polynomial_columns
    )

    polynomial_df = pd.DataFrame(
        polynomial_data,
        columns=feature_names,
        index=df.index
    )

    # Add only new polynomial features
    for column in polynomial_df.columns:

        if column not in polynomial_columns:
            df[f"poly_{column}"] = polynomial_df[column]

    return df


# ==========================================
# 6. COMPLETE FEATURE ENGINEERING
# ==========================================

def apply_feature_engineering(df):

    print("\nApplying feature engineering...")

    df = create_age_groups(df)

    df = create_financial_features(df)

    df = create_interaction_features(df)

    df = create_polynomial_features(df)

    return df


# ==========================================
# 7. MAIN FUNCTION
# ==========================================

def main():

    print("=" * 55)
    print("FEATURE ENGINEERING")
    print("=" * 55)

    # Load datasets
    train_df = pd.read_csv(
        DATA_DIR / "outlier_handled_train.csv"
    )

    test_df = pd.read_csv(
        DATA_DIR / "outlier_handled_test.csv"
    )

    print("\nOriginal training shape:", train_df.shape)
    print("Original testing shape:", test_df.shape)

    # Apply feature engineering
    train_df = apply_feature_engineering(train_df)

    test_df = apply_feature_engineering(test_df)

    # Save datasets
    train_df.to_csv(
        DATA_DIR / "feature_engineered_train.csv",
        index=False
    )

    test_df.to_csv(
        DATA_DIR / "feature_engineered_test.csv",
        index=False
    )

    print("\n" + "=" * 55)
    print("FEATURE ENGINEERING COMPLETED!")
    print("=" * 55)

    print("\nNew training shape:", train_df.shape)
    print("New testing shape:", test_df.shape)

    print("\nNew features created:")

    new_features = [
        "age_group",
        "net_capital",
        "log_capital_gains",
        "log_capital_losses",
        "log_dividends_from_stocks",
        "log_wage_per_hour",
        "age_work_interaction",
        "capital_gain_loss_interaction",
        "poly_age^2",
        "poly_age weeks_worked_in_year",
        "poly_weeks_worked_in_year^2"
    ]

    for feature in new_features:
        print("-", feature)

    print("\nSaved files:")
    print("1. feature_engineered_train.csv")
    print("2. feature_engineered_test.csv")


# ==========================================
# 8. EXECUTION
# ==========================================

if __name__ == "__main__":
    main()
