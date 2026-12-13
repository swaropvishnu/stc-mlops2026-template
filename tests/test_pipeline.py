
import json
import pathlib

import mlflow.sklearn
import numpy as np
import pandas as pd
import pytest

from src.prepare import preprocess_data

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
TARGET = "Machine failure"

EXPECTED_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    TARGET,
]


@pytest.fixture(scope="module")
def train_data():
    return pd.read_csv(DATA / "train.csv")


@pytest.fixture(scope="module")
def test_data():
    return pd.read_csv(DATA / "test.csv")


@pytest.fixture(scope="module")
def champion():
    return mlflow.sklearn.load_model("models:/ai4i-clf@champion")


# 1. Preprocessing: remove IDs and failure-mode leakage columns
def test_preprocessing():
    raw = pd.DataFrame({
        "UDI": [1],
        "Product ID": ["M123"],
        "Type": ["L"],
        "Air temperature [K]": [300],
        "Process temperature [K]": [310],
        "Rotational speed [rpm]": [1500],
        "Torque [Nm]": [40],
        "Tool wear [min]": [100],
        "Machine failure": [0],
        "TWF": [0],
        "HDF": [0],
        "PWF": [0],
        "OSF": [0],
        "RNF": [0],
    })

    result = preprocess_data(raw)

    assert "UDI" not in result.columns
    assert "Product ID" not in result.columns
    assert "TWF" not in result.columns
    assert result.loc[0, "Type"] == 0


# 2. Processed data schema
def test_processed_data_schema(train_data, test_data):
    assert train_data.columns.tolist() == EXPECTED_COLUMNS
    assert test_data.columns.tolist() == EXPECTED_COLUMNS


# 3. Processed data ranges and valid categories
def test_processed_data_ranges(train_data, test_data):
    df = pd.concat([train_data, test_data])

    assert set(df["Type"].unique()).issubset({0, 1, 2})
    assert set(df[TARGET].unique()).issubset({0, 1})

    assert df["Air temperature [K]"].between(295, 305).all()
    assert df["Process temperature [K]"].between(305, 315).all()
    assert df["Rotational speed [rpm]"].gt(0).all()
    assert df["Torque [Nm]"].gt(0).all()
    assert df["Tool wear [min]"].ge(0).all()


# 4. Model recall and precision requirements
def test_model_recall_threshold():
    metrics = json.loads((ROOT / "metrics.json").read_text())

    assert metrics["precision"] >= 0.50
    assert metrics["recall"] >= 0.75


# 5. Model must not depend on UDI or Product ID
def test_invariance_to_identifiers():
    raw = pd.DataFrame({
        "UDI": [1, 2],
        "Product ID": ["M123", "L456"],
        "Type": ["L", "M"],
        "Air temperature [K]": [300, 301],
        "Process temperature [K]": [310, 311],
        "Rotational speed [rpm]": [1500, 1600],
        "Torque [Nm]": [40, 45],
        "Tool wear [min]": [100, 120],
        "Machine failure": [0, 1],
        "TWF": [0, 0],
        "HDF": [0, 0],
        "PWF": [0, 0],
        "OSF": [0, 0],
        "RNF": [0, 0],
    })

    changed = raw.copy()
    changed["UDI"] = [9999, 8888]
    changed["Product ID"] = ["H999", "L888"]

    pd.testing.assert_frame_equal(
        preprocess_data(raw),
        preprocess_data(changed),
    )


# 6. Increasing torque and tool wear should not reduce
# average failure probability on the selected test sample.
def test_directional_failure_probability(champion, test_data):
    X = test_data.drop(columns=[TARGET]).head(200).copy()

    baseline = champion.predict_proba(X)[:, 1].mean()

    increased = X.copy()
    increased["Torque [Nm]"] = (
        increased["Torque [Nm]"] + 5
    ).clip(upper=80)

    increased["Tool wear [min]"] = (
        increased["Tool wear [min]"] + 20
    ).clip(upper=300)

    higher = champion.predict_proba(increased)[:, 1].mean()

    assert higher >= baseline, (
        f"Failure probability decreased: "
        f"baseline={baseline:.4f}, increased={higher:.4f}"
    )
