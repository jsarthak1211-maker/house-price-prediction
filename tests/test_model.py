"""Integration tests for trained model artifacts."""

import json
from pathlib import Path

import joblib
import pandas as pd

from src.preprocess import clean_data, encode_features, load_data, split_and_scale
from src.train import train_models


def test_training_saves_usable_model_and_metrics():
    """Training produces all required artifacts and a model that predicts test prices."""
    model, metrics, _ = train_models()
    project_root = Path(__file__).resolve().parents[1]
    model_path = project_root / "models" / "model.pkl"
    scaler_path = project_root / "models" / "scaler.pkl"
    columns_path = project_root / "models" / "columns.pkl"
    metrics_path = project_root / "models" / "metrics.json"
    assert model_path.is_file()
    assert scaler_path.is_file()
    assert columns_path.is_file()
    assert metrics_path.is_file()
    assert metrics["best_model"] in metrics["model_metrics"]
    assert metrics["best_r2"] >= 0.75
    assert set(metrics["model_metrics"]) == {
        "LinearRegression",
        "Ridge",
        "RandomForestRegressor",
        "GradientBoostingRegressor",
    }
    assert json.loads(metrics_path.read_text(encoding="utf-8"))["best_r2"] == metrics["best_r2"]

    features, target = encode_features(clean_data(load_data()))
    _, X_test, _, y_test, _ = split_and_scale(features, target)
    stored_columns = joblib.load(columns_path)
    X_test = X_test.reindex(columns=stored_columns, fill_value=0.0)
    predictions = joblib.load(model_path).predict(X_test)
    assert len(predictions) == len(y_test)
    assert pd.Series(predictions).notna().all()
