"""Evaluate saved model artifacts and create diagnostic visualizations."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.preprocess import clean_data, encode_features, load_data, split_and_scale


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
SCREENSHOTS_DIR = PROJECT_ROOT / "screenshots"


def evaluate_model() -> dict:
    """Print a formatted test-set report and save three model diagnostic charts."""
    data = clean_data(load_data())
    features, target = encode_features(data)
    _, X_test, _, y_test, _ = split_and_scale(features, target)
    model = joblib.load(MODELS_DIR / "model.pkl")
    columns = joblib.load(MODELS_DIR / "columns.pkl")
    X_test = X_test.reindex(columns=columns, fill_value=0.0)
    predictions = model.predict(X_test)
    metrics = {
        "MAE": float(mean_absolute_error(y_test, predictions)),
        "MSE": float(mean_squared_error(y_test, predictions)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "R²": float(r2_score(y_test, predictions)),
    }
    print("=" * 54)
    print("HOUSE PRICE MODEL - TEST SET EVALUATION")
    print("=" * 54)
    for name, value in metrics.items():
        report_name = "R2" if name == "R²" else name
        print(f"{report_name:>6}: {value:.4f}")
    print("Units: target values and MAE/RMSE are in INR Lakh.")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
        figure, axis = plt.subplots(figsize=(7, 6))
        axis.scatter(y_test, predictions, alpha=0.75)
        lower = min(float(y_test.min()), float(predictions.min()))
        upper = max(float(y_test.max()), float(predictions.max()))
        axis.plot([lower, upper], [lower, upper], "r--", linewidth=1)
        axis.set(
            title="Actual vs Predicted Prices",
            xlabel="Actual price (INR Lakh)",
            ylabel="Predicted price (INR Lakh)",
        )
        figure.tight_layout()
        figure.savefig(SCREENSHOTS_DIR / "actual_vs_pred.png", dpi=140)
        plt.close(figure)

        residuals = y_test.to_numpy() - predictions
        figure, axis = plt.subplots(figsize=(8, 5))
        axis.scatter(predictions, residuals, alpha=0.75)
        axis.axhline(0, color="red", linestyle="--")
        axis.set(
            title="Residuals vs Predicted",
            xlabel="Predicted price (INR Lakh)",
            ylabel="Residual (INR Lakh)",
        )
        figure.tight_layout()
        figure.savefig(SCREENSHOTS_DIR / "residuals.png", dpi=140)
        plt.close(figure)

        if hasattr(model, "feature_importances_"):
            importances = pd.Series(model.feature_importances_, index=columns).sort_values()
        elif hasattr(model, "coef_"):
            importances = pd.Series(np.abs(model.coef_), index=columns).sort_values()
        else:
            importances = pd.Series(dtype=float)
        if not importances.empty:
            figure, axis = plt.subplots(figsize=(8, 5))
            importances.plot(kind="barh", ax=axis)
            axis.set(
                title="Feature Importance",
                xlabel="Importance (absolute coefficient for linear models)",
            )
            figure.tight_layout()
            figure.savefig(SCREENSHOTS_DIR / "feature_importance.png", dpi=140)
            plt.close(figure)
        print("Plots saved: actual_vs_pred.png, residuals.png, feature_importance.png (if supported).")
    except Exception as error:
        print(f"Plot skipped ({error}). Metrics above are valid.")
    return metrics


if __name__ == "__main__":
    evaluate_model()
