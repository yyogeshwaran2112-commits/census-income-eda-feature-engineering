import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"
FIGURE_DIR = BASE_DIR / "reports" / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD DATASET
# ==========================================

def load_data():

    print("\nLoading dataset...")

    df = pd.read_csv(
        DATA_DIR / "outlier_handled_train.csv"
    )

    print("Dataset loaded successfully!")
    print("Dataset shape:", df.shape)

    return df


# ==========================================
# 3. STATISTICAL ANALYSIS
# ==========================================

def statistical_analysis(df):

    print("\n========== STATISTICAL ANALYSIS ==========")

    print("\nDataset Information:")

    df.info()

    print("\nNumerical Summary:")

    print(df.describe())

    print("\nMissing Values:")

    print(df.isnull().sum().sum())

    print("\nDuplicate Records:")

    print(df.duplicated().sum())


# ==========================================
# 4. INCOME DISTRIBUTION
# ==========================================

def income_distribution(df):

    print("\nAnalyzing income distribution...")

    print(df["income"].value_counts())

    plt.figure(figsize=(8, 5))

    sns.countplot(
        data=df,
        x="income",
        hue="income",
        palette="Set2",
        legend=False
    )

    plt.title("Income Class Distribution")
    plt.xlabel("Income Category")
    plt.ylabel("Number of People")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "income_distribution.png",
        dpi=300
    )

    plt.close()


# ==========================================
# 5. NUMERICAL DISTRIBUTIONS
# ==========================================

def numerical_distributions(df):

    numerical_columns = [
        "age",
        "wage_per_hour",
        "capital_gains",
        "capital_losses",
        "dividends_from_stocks",
        "weeks_worked_in_year"
    ]

    for column in numerical_columns:

        plt.figure(figsize=(8, 5))

        sns.histplot(
            data=df,
            x=column,
            bins=40
        )

        plt.title(f"Distribution of {column}")
        plt.xlabel(column)
        plt.ylabel("Frequency")

        plt.tight_layout()

        plt.savefig(
            FIGURE_DIR / f"{column}_distribution.png",
            dpi=300
        )

        plt.close()

        print(f"Generated: {column}")


# ==========================================
# 6. CATEGORICAL DISTRIBUTIONS
# ==========================================

def categorical_analysis(df):

    categorical_columns = [
        "education",
        "marital_status",
        "sex",
        "race",
        "class_of_worker"
    ]

    for column in categorical_columns:

        top_categories = (
            df[column]
            .value_counts()
            .head(10)
        )

        plt.figure(figsize=(10, 6))

        sns.barplot(
            x=top_categories.values,
            y=top_categories.index,
            hue=top_categories.index,
            palette="viridis",
            legend=False
        )

        plt.title(f"Distribution of {column}")
        plt.xlabel("Number of People")
        plt.ylabel(column)

        plt.tight_layout()

        plt.savefig(
            FIGURE_DIR / f"{column}_distribution.png",
            dpi=300
        )

        plt.close()

        print(f"Generated: {column}")


# ==========================================
# 7. CORRELATION HEATMAP
# ==========================================

def correlation_analysis(df):

    print("\nGenerating correlation heatmap...")

    numerical_columns = [
        "age",
        "wage_per_hour",
        "capital_gains",
        "capital_losses",
        "dividends_from_stocks",
        "num_persons_worked_for_employer",
        "weeks_worked_in_year"
    ]

    correlation_matrix = df[
        numerical_columns
    ].corr()

    plt.figure(figsize=(11, 8))

    sns.heatmap(
        correlation_matrix,
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )

    plt.title("Feature Correlation Heatmap")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "correlation_heatmap.png",
        dpi=300
    )

    plt.close()


# ==========================================
# 8. MAIN FUNCTION
# ==========================================

def main():

    print("\n====================================")
    print("EXPLORATORY DATA ANALYSIS")
    print("====================================")

    df = load_data()

    statistical_analysis(df)

    income_distribution(df)

    numerical_distributions(df)

    categorical_analysis(df)

    correlation_analysis(df)

    print("\n====================================")
    print("EDA COMPLETED SUCCESSFULLY!")
    print("====================================")

    print("\nVisualizations saved at:")
    print(FIGURE_DIR)


# ==========================================
# 9. PROGRAM EXECUTION
# ==========================================

if __name__ == "__main__":
    main()
