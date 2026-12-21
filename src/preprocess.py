"""Data cleaning and preprocessing for the SEER breast cancer data."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Status"

# Columns removed before training, and why
DROP_COLUMNS = [
    "Survival Months",  # leakage: it describes the outcome itself
    "differentiate",    # exact duplicate of Grade
    "6th Stage",        # built from T Stage and N Stage
]

#ordered categories turned into numbers (higher = more advanced)
ORDINAL_MAPS = {
    "T Stage": {"T1": 1, "T2": 2, "T3": 3, "T4": 4},
    "N Stage": {"N1": 1, "N2": 2, "N3": 3},
    "Grade": {"1": 1, "2": 2, "3": 3, "4": 4, "anaplastic; Grade IV": 4},
}

# Two-value columns turned into 0/1
BINARY_MAPS = {
    "A Stage": {"Regional": 0, "Distant": 1},
    "Estrogen Status": {"Negative": 0, "Positive": 1},
    "Progesterone Status": {"Negative": 0, "Positive": 1},
}

NUMERIC_FEATURES = [
    "Age",
    "Tumor Size",
    "Regional Node Examined",
    "Regional Node Positive",
    *ORDINAL_MAPS,
    *BINARY_MAPS,
]
CATEGORICAL_FEATURES = ["Race", "Marital Status"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_data(path: str) -> pd.DataFrame:
    """Read the raw CSV."""
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Fix column names, drop unused columns and turn ordered/yes-no text into numbers.

    Works on a copy, so the DataFrame passed in is never changed.
    """
    df = df.copy()
    df.columns = df.columns.str.strip()
    df = df.rename(columns={"Reginol Node Positive": "Regional Node Positive"})
    df = df.drop(columns=DROP_COLUMNS, errors="ignore")

    for col, mapping in {**ORDINAL_MAPS, **BINARY_MAPS}.items():
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().map(mapping)
    return df


def split_features_target(df: pd.DataFrame):
    """Return X (model inputs) and y (1 = Dead, 0 = Alive)."""
    X = df[FEATURES]
    y = (df[TARGET] == "Dead").astype(int)
    return X, y


def build_preprocessor() -> ColumnTransformer:
    """Fill gaps, scale number columns and one-hot encode text columns."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ])