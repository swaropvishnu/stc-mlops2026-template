
import json
import pathlib

import mlflow
import mlflow.sklearn
import optuna
import pandas as pd
import yaml

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    precision_recall_curve,
)
from sklearn.utils.class_weight import compute_sample_weight

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
TARGET = "Machine failure"
PRECISION_LIMIT = 0.50
N_TRIALS = 30


def get_model(trial, family):
    if family == "random_forest":
        return RandomForestClassifier(
            n_estimators=trial.suggest_int("n_estimators", 100, 400),
            max_depth=trial.suggest_int("max_depth", 4, 20),
            min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
            max_features=trial.suggest_categorical(
                "max_features", ["sqrt", "log2"]
            ),
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )

    return GradientBoostingClassifier(
        n_estimators=trial.suggest_int("n_estimators", 50, 250),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        max_depth=trial.suggest_int("max_depth", 1, 5),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
        subsample=trial.suggest_float("subsample", 0.7, 1.0),
        random_state=42,
    )


def find_best_threshold(y_true, probabilities):
    precision, recall, thresholds = precision_recall_curve(
        y_true, probabilities
    )

    eligible = [
        (r, p, t)
        for p, r, t in zip(
            precision[:-1], recall[:-1], thresholds
        )
        if p >= PRECISION_LIMIT
    ]

    if not eligible:
        return None

    # Highest recall, then highest precision
    return max(eligible, key=lambda x: (x[0], x[1]))[2]


def calculate_metrics(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)

    return {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
    }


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

    # 1. Load processed data
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")

    X = train.drop(columns=[TARGET])
    y = train[TARGET]

    X_test = test.drop(columns=[TARGET])
    y_test = test[TARGET]

    # 2. Split training data into training and validation
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42,
    )

    # 3. Configure MLflow
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("ai4i")

    # 4. Configure Optuna
    def objective(trial):

        family = trial.suggest_categorical(
            "model_family",
            ["random_forest", "gradient_boosting"],
        )

        model = get_model(trial, family)

        # Gradient Boosting uses balanced sample weights
        if family == "gradient_boosting":
            weights = compute_sample_weight(
                class_weight="balanced",
                y=y_train,
            )
            model.fit(X_train, y_train, sample_weight=weights)
        else:
            model.fit(X_train, y_train)

        probabilities = model.predict_proba(X_val)[:, 1]

        threshold = find_best_threshold(y_val, probabilities)

        # No feasible threshold: reject this trial
        if threshold is None:
            trial.set_user_attr("eligible", False)
            with mlflow.start_run(
                run_name=f"trial_{trial.number}",
                nested=True,
            ):
                mlflow.log_param("model_family", family)
                mlflow.set_tag("eligible", "false")
            return -1.0

        metrics = calculate_metrics(y_val, probabilities, threshold)

        trial.set_user_attr("eligible", True)
        trial.set_user_attr("precision", metrics["precision"])
        trial.set_user_attr("threshold", float(threshold))

        # Nested MLflow run
        with mlflow.start_run(
            run_name=f"trial_{trial.number}",
            nested=True,
        ):
            mlflow.log_params(trial.params)
            mlflow.log_param("decision_threshold", float(threshold))
            mlflow.log_metrics({
                f"validation_{k}": v
                for k, v in metrics.items()
            })
            mlflow.set_tag("eligible", "true")

        print(
            f"Trial {trial.number}: {family} | "
            f"Precision={metrics['precision']:.3f} | "
            f"Recall={metrics['recall']:.3f}"
        )

        # Objective: maximize failure recall
        return metrics["recall"]

    # 5. Run nested Optuna study
    with mlflow.start_run(run_name="optuna_search"):

        mlflow.log_param("number_of_trials", N_TRIALS)
        mlflow.log_param("precision_constraint", PRECISION_LIMIT)

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=42),
        )

        study.optimize(objective, n_trials=N_TRIALS)

        eligible_trials = [
            t for t in study.trials
            if t.user_attrs.get("eligible", False)
        ]

        if not eligible_trials:
            raise RuntimeError(
                "No trial achieved the minimum precision of 0.50. "
                "Try increasing the number of trials."
            )

        best_trial = max(
            eligible_trials,
            key=lambda t: t.value,
        )

        best_params = dict(best_trial.params)
        family = best_params.pop("model_family")
        best_threshold = best_trial.user_attrs["threshold"]

        # 6. Retrain best model using all training data
        class BestTrial:
            def suggest_int(self, name, *args, **kwargs):
                return best_params[name]

            def suggest_float(self, name, *args, **kwargs):
                return best_params[name]

            def suggest_categorical(self, name, *args, **kwargs):
                return best_params[name]

        final_model = get_model(BestTrial(), family)

        if family == "gradient_boosting":
            weights = compute_sample_weight(
                class_weight="balanced",
                y=y,
            )
            final_model.fit(X, y, sample_weight=weights)
        else:
            final_model.fit(X, y)

        # 7. Final evaluation on untouched test data
        test_probabilities = final_model.predict_proba(X_test)[:, 1]

        test_metrics = calculate_metrics(
            y_test,
            test_probabilities,
            best_threshold,
        )

        if test_metrics["precision"] < PRECISION_LIMIT:
            print(
                "WARNING: Final test precision is below 0.50. "
                "Validation eligibility does not guarantee test performance."
            )

        # 8. Log best model and results
        mlflow.log_params(best_params)
        mlflow.log_param("best_model_family", family)
        mlflow.log_param("decision_threshold", float(best_threshold))
        mlflow.log_param("best_trial_number", best_trial.number)

        mlflow.log_metrics({
            f"test_{k}": v
            for k, v in test_metrics.items()
        })

        mlflow.set_tag("best_model_family", family)

        mlflow.sklearn.log_model(
            final_model,
            name="model",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        cm = confusion_matrix(
            y_test,
            (test_probabilities >= best_threshold).astype(int),
            labels=[0, 1],
        )

        cm_df = pd.DataFrame(
            cm,
            index=["Actual_Normal", "Actual_Failure"],
            columns=["Predicted_Normal", "Predicted_Failure"],
        )

        mlflow.log_text(
            cm_df.to_csv(),
            "confusion_matrix.csv",
        )

        dvc_version = get_dvc_data_version()

        if dvc_version:
            mlflow.set_tag("dvc_data_version", dvc_version)
        else:
            print("Warning: DVC data version not found in dvc.lock")

        metrics_file = ROOT / "metrics.json"
        metrics_file.write_text(json.dumps(test_metrics, indent=2))
        mlflow.log_artifact(str(metrics_file))

        print("\n========== BEST MODEL ==========")
        print("Family:", family)
        print("Best trial:", best_trial.number)
        print("Best validation recall:", round(best_trial.value, 4))
        print("Validation precision:", best_trial.user_attrs["precision"])
        print("Decision threshold:", best_threshold)
        print("\nTest metrics:")
        print(json.dumps(test_metrics, indent=2))
        print("================================")


if __name__ == "__main__":
    main()
