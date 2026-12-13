
from prefect import flow, task

from src import validate
from src import train
from src import register_and_score


@task(name="Validate Data")
def validate_task():
    print("\n========== VALIDATION ==========")
    validate.main(str(validate.DEFAULT))
    print("Validation completed successfully.")


@task(name="Train Model")
def train_task():
    print("\n========== MODEL TRAINING ==========")
    train.main()
    print("Training completed successfully.")


@task(name="Register Model")
def register_task():
    print("\n========== MODEL REGISTRATION ==========")
    version = register_and_score.main()
    print("Registration completed successfully.")
    return version


@flow(name="AI4I-MLOps-Pipeline")
def ai4i_pipeline():

    validate_task()

    train_task()

    version = register_task()

    print("\n========== PIPELINE COMPLETED ==========")
    print("Registered model version:", version)

    return version


if __name__ == "__main__":
    ai4i_pipeline()
