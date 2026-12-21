"""Checks on the saved best model. Needs the data and model (run `dvc pull` first)."""

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src.preprocess import FEATURES, clean_data
from src.train import get_train_test, load_config

MIN_ROC_AUC = 0.70


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def model(config):
    return joblib.load(config["best_model_path"])


@pytest.fixture(scope="module")
def test_data(config):
    _, X_test, _, y_test = get_train_test(config)
    return X_test, y_test


def test_prediction_shape_and_type(model, test_data):
    X_test, _ = test_data
    preds = model.predict(X_test)
    proba = model.predict_proba(X_test)
    assert preds.shape == (len(X_test),)
    assert set(np.unique(preds)) <= {0, 1}
    assert proba.shape == (len(X_test), 2)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_meets_minimum_roc_auc(model, test_data):
    X_test, y_test = test_data
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    assert auc >= MIN_ROC_AUC


def test_probabilities_are_realistic(model, test_data):
    X_test, y_test = test_data
    mean_risk = model.predict_proba(X_test)[:, 1].mean()
    assert abs(mean_risk - y_test.mean()) < 0.03


def test_single_patient_like_the_app_sends(model):
    patient = pd.DataFrame([{
        "Age": 55, "Race": "White", "Marital Status": "Married",
        "T Stage": "T2", "N Stage": "N1", "Grade": "2", "A Stage": "Regional",
        "Tumor Size": 30, "Estrogen Status": "Positive", "Progesterone Status": "Positive",
        "Regional Node Examined": 14, "Regional Node Positive": 2,
    }])
    risk = model.predict_proba(clean_data(patient)[FEATURES])[0, 1]
    assert 0 < risk < 1