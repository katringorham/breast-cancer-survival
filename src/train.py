"""Train every experiment in configs/config.yaml and log each one to MLflow.

Run from the project folder:  python -m src.train
"""

import mlflow
import mlflow.sklearn
import yaml
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.evaluate import classification_metrics, cross_validate_model
from src.preprocess import build_preprocessor, clean_data, load_data, split_features_target

MODELS = {
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestClassifier,
    "gradient_boosting": GradientBoostingClassifier,
}


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_pipeline(model_name: str, params: dict) -> Pipeline:
    """Preprocessing + model in one object, so the app repeats the exact same steps."""
    return Pipeline([
        ("preprocess", build_preprocessor()),
        ("model", MODELS[model_name](**params)),
    ])


def get_train_test(config: dict):
    data_cfg = config["data"]
    df = clean_data(load_data(data_cfg["path"]))
    X, y = split_features_target(df)
    return train_test_split(
        X, y,
        test_size=data_cfg["test_size"],
        random_state=data_cfg["random_state"],
        stratify=y,
    )


def main():
    config = load_config()
    data_cfg = config["data"]
    X_train, X_test, y_train, y_test = get_train_test(config)

    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    for exp in config["experiments"]:
        with mlflow.start_run(run_name=exp["name"]):
            pipeline = build_pipeline(exp["model"], exp["params"])

            # 1. Score on the training rows with cross-validation (used to choose the model)
            cv_scores = cross_validate_model(
                pipeline, X_train, y_train, config["cv_folds"], data_cfg["random_state"]
            )

            # 2. Fit on all training rows, then report on the held-out test set
            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)
            y_proba = pipeline.predict_proba(X_test)[:, 1]
            test_scores = {
                f"test_{k}": v for k, v in classification_metrics(y_test, y_pred, y_proba).items()
            }

            # 3. Log settings, data description, scores and the model
            mlflow.log_param("model_type", exp["model"])
            mlflow.log_params(exp["params"])
            mlflow.log_params({
                "data_path": data_cfg["path"],
                "data_description": data_cfg["description"],
                "n_train_rows": len(X_train),
                "n_test_rows": len(X_test),
                "test_size": data_cfg["test_size"],
                "split_random_state": data_cfg["random_state"],
                "cv_folds": config["cv_folds"],
            })
            mlflow.log_metrics({**cv_scores, **test_scores})
            mlflow.sklearn.log_model(
                pipeline,
                name="model",
                serialization_format="cloudpickle",
                input_example=X_train.head(3),
            )

            print(
                f"{exp['name']:<28} cv_roc_auc={cv_scores['cv_roc_auc']:.3f}  "
                f"cv_recall={cv_scores['cv_recall']:.3f}  test_roc_auc={test_scores['test_roc_auc']:.3f}"
            )


if __name__ == "__main__":
    main()