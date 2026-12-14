import pandas as pd
from pathlib import Path

# --------------------------------------------------
# 1. SET PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

# Numerical columns for outlier detection
NUMERICAL_COLUMNS = [
    "age",
    "wage_per_hour",
    "capital_gains",
    "capital_losses",
    "dividends_from_stocks",
    "weeks_worked_in_year"
]

# Features containing many zero values
ZERO_INFLATED_COLUMNS = [
    "wage_per_hour",
    "capital_gains",
    "capital_losses",
    "dividends_from_stocks"
]


# --------------------------------------------------
# 2. CALCULATE IQR UPPER BOUND
# --------------------------------------------------

def calculate_positive_iqr_bound(series):

    # Consider only positive values
    positive_values = series[series > 0]

    if positive_values.empty:
        return None

    q1 = positive_values.quantile(0.25)
    q3 = positive_values.quantile(0.75)

    iqr = q3 - q1

    upper_bound = q3 + (1.5 * iqr)

    return upper_bound


# --------------------------------------------------
# 3. HANDLE OUTLIERS
# --------------------------------------------------

def handle_outliers(train_df, test_df):

    print("\nOUTLIER DETECTION AND HANDLING")
    print("=" * 55)

    for column in NUMERICAL_COLUMNS:

        print(f"\nFeature: {column}")

        # ------------------------------------------
        # ZERO-INFLATED FEATURES
        # ------------------------------------------

        if column in ZERO_INFLATED_COLUMNS:

            upper_bound = calculate_positive_iqr_bound(
                train_df[column]
            )

            if upper_bound is None:
                print("No positive values found.")
                continue

            # Count outliers before handling
            train_outliers = (
                train_df[column] > upper_bound
            ).sum()

            test_outliers = (
                test_df[column] > upper_bound
            ).sum()

            # Cap only values above the upper boundary
            train_df[column] = train_df[column].clip(
                upper=upper_bound
            )

            test_df[column] = test_df[column].clip(
                upper=upper_bound
            )

            print(f"Upper boundary: {upper_bound:.2f}")

        # ------------------------------------------
        # NORMAL NUMERICAL FEATURES
        # ------------------------------------------

        else:

            q1 = train_df[column].quantile(0.25)
            q3 = train_df[column].quantile(0.75)

            iqr = q3 - q1

            lower_bound = max(
                0,
                q1 - (1.5 * iqr)
            )

            upper_bound = q3 + (1.5 * iqr)

            # Count outliers before handling
            train_outliers = (
                (train_df[column] < lower_bound) |
                (train_df[column] > upper_bound)
            ).sum()

            test_outliers = (
                (test_df[column] < lower_bound) |
                (test_df[column] > upper_bound)
            ).sum()

            # Cap values outside the boundaries
            train_df[column] = train_df[column].clip(
                lower=lower_bound,
                upper=upper_bound
            )

            test_df[column] = test_df[column].clip(
                lower=lower_bound,
                upper=upper_bound
            )

            print(f"Lower boundary: {lower_bound:.2f}")
            print(f"Upper boundary: {upper_bound:.2f}")

        # ------------------------------------------
        # DISPLAY RESULTS
        # ------------------------------------------

        print(f"Training outliers: {train_outliers}")
        print(f"Testing outliers: {test_outliers}")

    return train_df, test_df


# --------------------------------------------------
# 4. MAIN FUNCTION
# --------------------------------------------------

def main():

    print("Loading cleaned datasets...")

    train_path = DATA_DIR / "cleaned_train.csv"
    test_path = DATA_DIR / "cleaned_test.csv"

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    print("\nOriginal dataset shapes:")
    print("Training:", train_df.shape)
    print("Testing:", test_df.shape)

    # Handle outliers
    train_df, test_df = handle_outliers(
        train_df,
        test_df
    )

    # Save processed datasets
    train_df.to_csv(
        DATA_DIR / "outlier_handled_train.csv",
        index=False
    )

    test_df.to_csv(
        DATA_DIR / "outlier_handled_test.csv",
        index=False
    )

    print("\n" + "=" * 55)
    print("OUTLIER HANDLING COMPLETED!")
    print("=" * 55)

    print("Processed training shape:", train_df.shape)
    print("Processed testing shape:", test_df.shape)

    print("\nSaved files:")
    print("1. outlier_handled_train.csv")
    print("2. outlier_handled_test.csv")


# --------------------------------------------------
# 5. EXECUTE PROGRAM
# --------------------------------------------------

if __name__ == "__main__":
    main()