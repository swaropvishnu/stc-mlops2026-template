
import pathlib

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "ai4i"
MODEL_NAME = "ai4i-clf"
MODEL_ALIAS = "champion"


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient(tracking_uri=TRACKING_URI)

    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)

    if experiment is None:
        raise RuntimeError("Experiment ai4i not found.")

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="tags.mlflow.runName = 'optuna_search'",
        order_by=["attributes.start_time DESC"],
        max_results=1
    )

    if not runs:
        raise RuntimeError("Optuna parent run not found.")

    best_run = runs[0]
    run_id = best_run.info.run_id

    model_uri = f"runs:/{run_id}/model"
    threshold = float(best_run.data.params["decision_threshold"])

    print("Source Run ID:", run_id)
    print("Decision Threshold:", threshold)

    registered_model = mlflow.register_model(
        model_uri=model_uri,
        name=MODEL_NAME
    )

    version = registered_model.version

    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias=MODEL_ALIAS,
        version=version
    )

    print(f"\nModel registered: {MODEL_NAME}")
    print("Model version:", version)
    print("Alias assigned:", MODEL_ALIAS)

    champion_uri = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
    model = mlflow.sklearn.load_model(champion_uri)

    print("\nLoaded model:", champion_uri)

    test = pd.read_csv(DATA / "test.csv")
    X = test.drop(columns=["Machine failure"]).head(5)
    actual = test["Machine failure"].head(5)

    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    results = pd.DataFrame({
        "Actual": actual.values,
        "Failure_Probability": probabilities.round(4),
        "Predicted": predictions
    })

    print("\nFive test predictions:")
    print(results.to_string(index=False))

    return version


if __name__ == "__main__":
    main()
