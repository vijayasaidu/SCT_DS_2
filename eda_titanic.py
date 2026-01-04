"""
eda_titanic.py

Data cleaning and exploratory data analysis (EDA) for the Titanic dataset (seaborn).
Outputs summary tables and saves figures to ./figures/

Requirements:
    pip install pandas numpy matplotlib seaborn missingno

Run:
    python eda_titanic.py
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Optional: better missing data visualization
try:
    import missingno as msno
    MISSINGNO_AVAILABLE = True
except Exception:
    MISSINGNO_AVAILABLE = False

sns.set(style="whitegrid", context="talk")

FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)


def load_data():
    """Load the Titanic dataset from seaborn."""
    df = sns.load_dataset("titanic")
    return df


def overview(df):
    """Quick overview: shape, columns, dtypes, missing counts, head."""
    print("Dataset shape:", df.shape)
    print("\nColumns and types:")
    print(df.dtypes)
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nMissing values per column:")
    print(df.isna().sum().sort_values(ascending=False))


def initial_plots(df):
    """Basic univariate plots for key variables."""
    plt.figure(figsize=(10, 5))
    sns.countplot(x="survived", data=df)
    plt.title("Count of Survival (0 = No, 1 = Yes)")
    plt.savefig(os.path.join(FIG_DIR, "survival_count.png"))
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.countplot(x="sex", hue="survived", data=df)
    plt.title("Survival by Sex")
    plt.savefig(os.path.join(FIG_DIR, "survival_by_sex.png"))
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.countplot(x="pclass", hue="survived", data=df)
    plt.title("Survival by Passenger Class (Pclass)")
    plt.savefig(os.path.join(FIG_DIR, "survival_by_pclass.png"))
    plt.close()

    plt.figure(figsize=(10, 5))
    sns.histplot(df["age"].dropna(), bins=30, kde=True)
    plt.title("Age distribution")
    plt.savefig(os.path.join(FIG_DIR, "age_dist.png"))
    plt.close()

    plt.figure(figsize=(10, 5))
    sns.histplot(df["fare"].dropna(), bins=40, kde=False)
    plt.xscale("log")
    plt.title("Fare distribution (log scale)")
    plt.savefig(os.path.join(FIG_DIR, "fare_dist_log.png"))
    plt.close()


def clean_and_engineer(df):
    """Clean dataset and create features."""
    df_clean = df.copy()

    # Drop exact duplicates if any
    df_clean = df_clean.drop_duplicates()

    # Convert survived to int (if boolean)
    if df_clean["survived"].dtype == bool:
        df_clean["survived"] = df_clean["survived"].astype(int)

    # Deck has many missing values; create deck_known indicator and fill deck NA with 'Unknown'
    df_clean["deck_known"] = (~df_clean["deck"].isna()).astype(int)
    df_clean["deck"] = df_clean["deck"].fillna("Unknown")

    # Embarked: fill missing with mode
    if df_clean["embarked"].isna().sum() > 0:
        embarked_mode = df_clean["embarked"].mode().iat[0]
        df_clean["embarked"] = df_clean["embarked"].fillna(embarked_mode)

    # Age: use median imputation stratified by sex and pclass
    # Compute medians by group
    medians = df_clean.groupby(["sex", "pclass"])["age"].median()
    def impute_age(row):
        if pd.isna(row["age"]):
            return medians.loc[row["
