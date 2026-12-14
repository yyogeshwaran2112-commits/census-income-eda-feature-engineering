import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "raw" / "kdd"
OUTPUT_DIR = BASE_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Dataset column names
COLUMNS = [
    "age",
    "class_of_worker",
    "detailed_industry_recode",
    "detailed_occupation_recode",
    "education",
    "wage_per_hour",
    "enroll_in_edu_inst_last_wk",
    "marital_status",
    "major_industry_code",
    "major_occupation_code",
    "race",
    "hispanic_origin",
    "sex",
    "member_of_labor_union",
    "reason_for_unemployment",
    "full_or_part_time_employment_status",
    "capital_gains",
    "capital_losses",
    "dividends_from_stocks",
    "tax_filer_status",
    "region_of_previous_residence",
    "state_of_previous_residence",
    "detailed_household_and_family_status",
    "detailed_household_summary_in_household",
    "instance_weight",
    "migration_code_change_in_msa",
    "migration_code_change_in_reg",
    "migration_code_move_within_reg",
    "live_in_this_house_1_year_ago",
    "migration_prev_res_in_sunbelt",
    "num_persons_worked_for_employer",
    "family_members_under_18",
    "country_of_birth_father",
    "country_of_birth_mother",
    "country_of_birth_self",
    "citizenship",
    "own_business_or_self_employed",
    "fill_inc_questionnaire_for_veterans_admin",
    "veterans_benefits",
    "weeks_worked_in_year",
    "year",
    "income"
]


def load_dataset(filename):

    file_path = DATA_DIR / filename

    df = pd.read_csv(
        file_path,
        header=None,
        names=COLUMNS,
        skipinitialspace=True,
        na_values=["?"],
        skip_blank_lines=True
    )

    # Remove unnecessary spaces
    for column in df.select_dtypes(include="object").columns:
        df[column] = df[column].str.strip()

    # Clean target labels
    df["income"] = df["income"].str.rstrip(".")

    return df


def clean_dataset(df):

    print("\nCleaning dataset...")

    # Check missing values
    print("Missing values before cleaning:", df.isnull().sum().sum())

    # Remove duplicate rows
    before = len(df)
    df = df.drop_duplicates()
    removed = before - len(df)

    print("Duplicate rows removed:", removed)

    # Convert numerical columns
    numerical_columns = [
        "age",
        "wage_per_hour",
        "capital_gains",
        "capital_losses",
        "dividends_from_stocks",
        "instance_weight",
        "num_persons_worked_for_employer",
        "weeks_worked_in_year",
        "year"
    ]

    for column in numerical_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Fill missing numerical values with median
    for column in numerical_columns:
        df[column] = df[column].fillna(df[column].median())

    # Fill missing categorical values with mode
    categorical_columns = df.select_dtypes(
        include="object"
    ).columns

    for column in categorical_columns:
        if df[column].isnull().any():
            mode_value = df[column].mode()

            if not mode_value.empty:
                df[column] = df[column].fillna(mode_value[0])

    print("Missing values after cleaning:", df.isnull().sum().sum())

    return df


def main():

    print("Loading training dataset...")

    train_df = load_dataset("census-income.data")

    print("Training shape:", train_df.shape)

    print("\nLoading testing dataset...")

    test_df = load_dataset("census-income.test")

    print("Testing shape:", test_df.shape)

    train_df = clean_dataset(train_df)
    test_df = clean_dataset(test_df)

    # Save processed datasets
    train_df.to_csv(
        OUTPUT_DIR / "cleaned_train.csv",
        index=False
    )

    test_df.to_csv(
        OUTPUT_DIR / "cleaned_test.csv",
        index=False
    )

    print("\nDataset cleaning completed!")

    print("Processed training shape:", train_df.shape)
    print("Processed testing shape:", test_df.shape)


if __name__ == "__main__":
    main()