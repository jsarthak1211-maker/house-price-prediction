"""Train, compare, and persist the house-price regression models."""

import json
from pathlib import Path

from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.preprocess import (
    clean_data,
    encode_features,
    load_data,
    save_artifacts,
    split_and_scale,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def train_models():
    """Fit four regressors, select by held-out R², and save reproducible artifacts."""
    raw_data = load_data()
    data = clean_data(raw_data)
    features, target = encode_features(data)
    X_train, X_test, y_train, y_test, scaler = split_and_scale(features, target)
    models = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0, random_state=42),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=300, max_depth=12, min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
        "GradientBoostingRegressor": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=2, random_state=42
        ),
    }

    results = {}
    fitted_models = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        results[name] = {
            "mae": float(mean_absolute_error(y_test, predictions)),
            "mse": float(mean_squared_error(y_test, predictions)),
            "rmse": float(mean_squared_error(y_test, predictions) ** 0.5),
            "r2": float(r2_score(y_test, predictions)),
        }
        fitted_models[name] = model

    best_name = max(results, key=lambda model_name: results[model_name]["r2"])
    metrics = {
        "best_model": best_name,
        "best_r2": results[best_name]["r2"],
        "target_unit": "₹ Lakh",
        "random_state": 42,
        "rows_after_cleaning": int(len(data)),
        "locations": sorted(raw_data["Location"].unique().tolist()),
        "price_range_lakh": [
            float(raw_data["Price"].min()),
            float(raw_data["Price"].max()),
        ],
        "model_metrics": results,
    }
    save_artifacts(fitted_models[best_name], scaler, features.columns, metrics)
    metrics_path = PROJECT_ROOT / "models" / "metrics.json"
    print("Model comparison (test set):")
    for name, values in results.items():
        print(
            f"{name:28s} R2={values['r2']:.3f} "
            f"MAE=INR {values['mae']:.2f} lakh RMSE=INR {values['rmse']:.2f} lakh"
        )
    print(f"\nSelected: {best_name} (R2={metrics['best_r2']:.3f})")
    print(f"Saved model artifacts and metrics to {PROJECT_ROOT / 'models'}")
    with metrics_path.open("r", encoding="utf-8") as metrics_file:
        return fitted_models[best_name], metrics, json.load(metrics_file)


if __name__ == "__main__":
    train_models()
