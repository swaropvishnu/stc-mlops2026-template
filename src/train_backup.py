
"""Train a baseline failure classifier and log results to MLflow."""

import json
import pathlib

import mlflow
import mlflow.sklearn
import pandas as pd
import yaml

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
TARGET = "Machine failure"


def get_dvc_data_version():
    lock_file = ROOT / "dvc.lock"

    if not lock_file.exists():
        return None

    lock = yaml.safe_load(lock_file.read_text()) or {}
    versions = []

    def find_hashes(obj):
        if isinstance(obj, dict):
            path = str(obj.get("path", "")).replace("\\", "/")

            if path.startswith("data/processed") and obj.get("md5"):
                versions.append(f"{path}:{obj['md5']}")

            for value in obj.values():
                find_hashes(value)

        elif isinstance(obj, list):
            for value in obj:
                find_hashes(value)

    find_hashes(lock)

    return "|".join(versions) if versions else None


def main():

    # 1. Read parameters and datasets
    p = yaml.safe_load((ROOT / "params.yaml").read_text())["train"]

    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")

    # 2. Separate features and target
    # Exclude identifiers from model features
    X_tr = train.drop(columns=[TARGET, "UDI", "Product ID"], errors="ignore")
    y_tr = train[TARGET]

    X_te = test.drop(columns=[TARGET, "UDI", "Product ID"], errors="ignore")
    y_te = test[TARGET]

    # 3. Configure MLflow
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("ai4i")

    # 4. Create model
    if p["model"] == "logistic_regression":

        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced"
            )
        )

    else:

        model = RandomForestClassifier(
            n_estimators=p["n_estimators"],
            max_depth=p["max_depth"],
            class_weight="balanced",
            random_state=p["seed"],
            n_jobs=-1
        )

    # 5. Start MLflow experiment run
    with mlflow.start_run():

        # Log model parameters
        mlflow.log_params(p)

        # Train model
        model.fit(X_tr, y_tr)

        # Predict test data
        pred = model.predict(X_te)

        # Calculate evaluation metrics
        metrics = {
            "accuracy": accuracy_score(y_te, pred),
            "precision": precision_score(
                y_te, pred, zero_division=0
            ),
            "recall": recall_score(
                y_te, pred, zero_division=0
            ),
            "f1": f1_score(
                y_te, pred, zero_division=0
            ),
        }

        # Log evaluation metrics
        mlflow.log_metrics(metrics)

        # Generate and log confusion matrix
        cm = confusion_matrix(y_te, pred, labels=[0, 1])

        cm_df = pd.DataFrame(
            cm,
            index=["Actual_Normal", "Actual_Failure"],
            columns=["Predicted_Normal", "Predicted_Failure"]
        )

        mlflow.log_text(
            cm_df.to_csv(),
            "confusion_matrix.csv"
        )

        # Log DVC data version
        dvc_version = get_dvc_data_version()

        if dvc_version:
            mlflow.set_tag("dvc_data_version", dvc_version)
        else:
            print("Warning: DVC data version not found in dvc.lock")

        # Log trained model
        # mlflow.sklearn.log_model(
        #     model,
        #     artifact_path="model"
        # )
        mlflow.sklearn.log_model(
        model,
        name="model",
        skops_trusted_types=["sklearn.tree._tree.Tree"]
        )

        # Save metrics locally
        metrics_file = ROOT / "metrics.json"
        metrics_file.write_text(
            json.dumps(metrics, indent=2)
        )

        # Save metrics as MLflow artifact
        mlflow.log_artifact(str(metrics_file))

        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
