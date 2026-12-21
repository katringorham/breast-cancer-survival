"""Compare all MLflow runs, pick the best one and save it for the app.

Run from the project folder (after src.train):  python -m src.compare_experiments
"""

import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

from src.train import load_config

RANK_BY = "metrics.cv_roc_auc"  # chosen on training-data cross-validation, not the test set
SHOW = [
    "tags.mlflow.runName",
    "params.model_type",
    "metrics.cv_roc_auc",
    "metrics.cv_recall",
    "metrics.cv_precision",
    "metrics.cv_f1",
    "metrics.test_roc_auc",
    "metrics.test_recall",
]


def main():
    config = load_config()
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])

    runs = mlflow.search_runs(
        experiment_names=[config["mlflow"]["experiment_name"]],
        order_by=[f"{RANK_BY} DESC"],
    )
    print(runs[SHOW].round(3).to_string(index=False))

    best = runs.iloc[0]
    run_id = best["run_id"]
    print(f"\nBest run: {best['tags.mlflow.runName']} (cv_roc_auc = {best[RANK_BY]:.3f})")

    MlflowClient().set_tag(run_id, "best_model", "true")

    model = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
    out_path = Path(config["best_model_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_path)

    info = {
        "run_id": run_id,
        "run_name": best["tags.mlflow.runName"],
        "model_type": best["params.model_type"],
        "metrics": {
            col.replace("metrics.", ""): round(float(best[col]), 4)
            for col in runs.columns
            if col.startswith("metrics.")
        },
    }
    out_path.with_suffix(".json").write_text(json.dumps(info, indent=2))
    print(f"Saved model to {out_path} and details to {out_path.with_suffix('.json')}")


if __name__ == "__main__":
    main()