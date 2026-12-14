# Census Income Analysis – EDA & Feature Engineering

An end-to-end data analysis and machine learning project using the UCI Census-Income (KDD) dataset. This project focuses on data cleaning, exploratory data analysis, outlier handling, feature engineering, automated preprocessing, and income classification through an interactive Streamlit dashboard.

## Project Overview

The objective is to analyze census information and build a machine learning model that predicts whether an individual's annual income falls into one of two categories:

- Below or equal to $50,000
- Above $50,000

The project uses Python-based data science libraries and Scikit-learn to create a reusable machine learning pipeline.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## Dataset

**Dataset:** Census-Income (KDD)

**Source:** UCI Machine Learning Repository

The dataset contains demographic, employment, education, and financial information.

Training dataset: 199,523 original records  
Testing dataset: 99,762 original records

Missing values are represented by `?` in the original dataset.

## Project Structure

```text
Week-2-eda-feature-engineering/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   └── income_prediction_pipeline.joblib
│
├── notebooks/
│   └── exploratory_analysis.ipynb
│
├── reports/
│   └── figures/
│
├── src/
│   ├── data_cleaning.py
│   ├── outlier_detection.py
│   ├── visualization.py
│   ├── feature_engineering.py
│   └── pipeline.py
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Implementation

### 1. Data Cleaning

- Loaded the Census-Income training and testing datasets.
- Handled missing values.
- Removed duplicate records within each dataset.
- Converted data into appropriate formats.
- Cleaned inconsistent target labels.

### 2. Outlier Detection and Handling

- Used the Interquartile Range (IQR) method.
- Identified outliers in numerical features.
- Applied appropriate upper-bound clipping.
- Preserved zero-heavy financial features.

### 3. Exploratory Data Analysis

Performed statistical analysis and visualized:

- Income distribution
- Age distribution
- Wage distribution
- Capital gains and losses
- Dividends
- Education
- Marital status
- Gender
- Race
- Correlation heatmap

### 4. Feature Engineering

Created additional features:

- Age groups
- Net capital
- Log-transformed financial features
- Age-work interaction
- Capital gain-loss interaction
- Polynomial features

### 5. Automated Preprocessing Pipeline

Developed a Scikit-learn pipeline containing:

- SimpleImputer
- StandardScaler
- OneHotEncoder
- ColumnTransformer
- Logistic Regression

The pipeline automates numerical and categorical preprocessing before model prediction.

### 6. Interactive Dashboard

Developed a Streamlit dashboard with:

- Dataset overview
- Statistical exploration
- EDA visualizations
- Individual income prediction
- Batch CSV prediction

## Model Performance

The initial Logistic Regression model achieved the following results on the provided test dataset:

| Metric | Score |
|---|---:|
| Accuracy | 85.70% |
| Precision | 29.06% |
| Recall | 89.15% |
| F1-score | 43.83% |

The dataset has an imbalanced income distribution. Class weighting was used to improve the model's ability to identify the minority income category.

These results represent the initial model baseline.

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/yyogeshwaran2112-commits/census-income-eda-feature-engineering.git
```

### 2. Navigate to the project

```bash
cd census-income-eda-feature-engineering
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the processing scripts

Run the scripts in this order:

```bash
python src/data_cleaning.py
python src/outlier_detection.py
python src/visualization.py
python src/feature_engineering.py
python src/pipeline.py
```

### 5. Launch the Streamlit dashboard

```bash
streamlit run app.py
```

Open the local application at:

```text
http://localhost:8501
```

**Dataset requirement:** Download the Census-Income (KDD) dataset from the UCI repository and place the extracted files in `data/raw/kdd/` before running the processing scripts.

## Future Improvements

- Experiment with Random Forest and other classification algorithms.
- Improve precision and F1-score.
- Perform hyperparameter tuning.
- Add additional model evaluation visualizations.
- Improve the dashboard interface.
- Deploy the application online.

## Learning Outcomes

Through this project, I gained practical experience in:

- Data preprocessing and cleaning
- Exploratory data analysis
- Statistical visualization
- Outlier detection
- Feature engineering
- Machine learning pipelines
- Model evaluation
- Interactive dashboard development

## Acknowledgements

Dataset provided by the UCI Machine Learning Repository.

Developed as part of the Week 2 internship project on Exploratory Data Analysis and Feature Engineering.