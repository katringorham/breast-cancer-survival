import numpy as np
import pandas as pd
import pytest

from src.preprocess import (
    NUMERIC_FEATURES,
    build_preprocessor,
    clean_data,
    split_features_target,
)


@pytest.fixture
def raw_df():
    """A tiny hand-made sample with the same columns as the real CSV."""
    return pd.DataFrame({
        "Age": [45, 60, 38, 52, 67, 55],
        "Race": ["White", "Black", "Other", "White", "White", "Black"],
        "Marital Status": ["Married", "Single", "Divorced", "Married", "Widowed", "Married"],
        "T Stage ": ["T1", "T2", "T3", "T4", "T2", "T1"],
        "N Stage": ["N1", "N2", "N3", "N1", "N1", "N2"],
        "6th Stage": ["IIA", "IIIA", "IIIC", "IIIB", "IIB", "IIA"],
        "differentiate": [
            "Well differentiated", "Moderately differentiated", "Poorly differentiated",
            "Undifferentiated", "Moderately differentiated", "Well differentiated",
        ],
        "Grade": ["1", "2", "3", " anaplastic; Grade IV", "2", "1"],
        "A Stage": ["Regional", "Regional", "Distant", "Regional", "Regional", "Distant"],
        "Tumor Size": [12, 25, 60, 90, 30, 18],
        "Estrogen Status": ["Positive", "Negative", "Positive", "Positive", "Negative", "Positive"],
        "Progesterone Status": ["Positive", "Positive", "Negative", "Positive", "Negative", "Positive"],
        "Regional Node Examined": [10, 14, 20, 8, 15, 12],
        "Reginol Node Positive": [1, 3, 12, 2, 1, 4],
        "Survival Months": [80, 60, 20, 30, 95, 70],
        "Status": ["Alive", "Alive", "Dead", "Dead", "Alive", "Alive"],
    })


def test_missing_values_are_filled(raw_df):
    raw_df["Tumor Size"] = raw_df["Tumor Size"].astype(float)
    raw_df.loc[0, "Tumor Size"] = np.nan
    raw_df.loc[1, "Race"] = np.nan
    X, _ = split_features_target(clean_data(raw_df))
    out = build_preprocessor().fit_transform(X)
    assert not np.isnan(out).any()


def test_categoricals_are_encoded(raw_df):
    clean = clean_data(raw_df)
    assert clean["T Stage"].tolist() == [1, 2, 3, 4, 2, 1]
    assert clean["Grade"].tolist() == [1, 2, 3, 4, 2, 1]
    assert clean["Estrogen Status"].tolist() == [1, 0, 1, 1, 0, 1]

    X, _ = split_features_target(clean)
    names = build_preprocessor().fit(X).get_feature_names_out()
    assert "cat__Race_Black" in names
    assert "cat__Marital Status_Married" in names


def test_numeric_features_are_scaled(raw_df):
    X, _ = split_features_target(clean_data(raw_df))
    out = build_preprocessor().fit_transform(X)
    numeric = out[:, : len(NUMERIC_FEATURES)]
    assert np.allclose(numeric.mean(axis=0), 0, atol=1e-9)
    assert np.allclose(numeric.std(axis=0), 1)


def test_clean_data_does_not_modify_original(raw_df):
    before = raw_df.copy()
    clean_data(raw_df)
    pd.testing.assert_frame_equal(raw_df, before)


def test_unused_columns_dropped_and_names_fixed(raw_df):
    clean = clean_data(raw_df)
    for col in ["Survival Months", "differentiate", "6th Stage"]:
        assert col not in clean.columns
    assert "T Stage" in clean.columns
    assert "Regional Node Positive" in clean.columns


def test_target_is_one_for_dead(raw_df):
    _, y = split_features_target(clean_data(raw_df))
    assert y.tolist() == [0, 0, 1, 1, 0, 0]