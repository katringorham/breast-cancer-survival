"""Model evaluation helpers. Class 1 = Dead (the group we most need to catch)."""

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate

SCORERS = {
    "roc_auc": "roc_auc",
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
    "f1": "f1",
}


def classification_metrics(y_true, y_pred, y_proba) -> dict:
    """Scores for one set of predictions (used on the held-out test set)."""
    return {
        "roc_auc": roc_auc_score(y_true, y_proba),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }


def cross_validate_model(pipeline, X, y, folds: int, random_state: int) -> dict:
    """Average scores over k folds of the TRAINING rows. Used to pick the best model."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    results = cross_validate(pipeline, X, y, cv=cv, scoring=SCORERS)
    return {f"cv_{name}": results[f"test_{name}"].mean() for name in SCORERS}