"""Dataset cleaning, feature encoding, train-test splitting, and artifact saving."""

import json
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_COLUMNS = ["Area", "Bedrooms", "Bathrooms", "Location", "Age", "Parking", "Price"]
NUMERIC_COLUMNS = ["Area", "Bedrooms", "Bathrooms", "Age", "Price"]
FEATURE_COLUMNS = ["Area", "Bedrooms", "Bathrooms", "Location", "Age", "Parking"]


def load_data(path: Path = PROJECT_ROOT / "data" / "house_data.csv") -> pd.DataFrame:
    """Load a CSV dataset and fail clearly when it is missing or malformed."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    data = pd.read_csv(path)
    missing_columns = sorted(set(EXPECTED_COLUMNS) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")
    return data[EXPECTED_COLUMNS].copy()


def clean_data(data: pd.DataFrame) -> pd.DataFrame:
    """Normalize values, fill missing values, remove duplicates, and filter IQR outliers."""
    cleaned = data.copy()
    missing_columns = sorted(set(EXPECTED_COLUMNS) - set(cleaned.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")
    cleaned = cleaned[EXPECTED_COLUMNS]
    for column in NUMERIC_COLUMNS:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
        median = cleaned[column].median()
        if pd.isna(median):
            raise ValueError(f"Column '{column}' must contain at least one numeric value.")
        cleaned[column] = cleaned[column].fillna(median)
    location_mode = cleaned["Location"].mode()
    parking_mode = cleaned["Parking"].mode()
    cleaned["Location"] = cleaned["Location"].fillna(
        location_mode.iloc[0] if not location_mode.empty else "Unknown"
    )
    cleaned["Parking"] = cleaned["Parking"].fillna(
        parking_mode.iloc[0] if not parking_mode.empty else "No"
    )
    cleaned["Location"] = cleaned["Location"].astype(str).str.strip()
    cleaned["Parking"] = cleaned["Parking"].astype(str).str.strip().str.title()
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    for column in NUMERIC_COLUMNS:
        q1 = cleaned[column].quantile(0.25)
        q3 = cleaned[column].quantile(0.75)
        iqr = q3 - q1
        if iqr > 0:
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            cleaned = cleaned.loc[cleaned[column].between(lower_bound, upper_bound)]
    if cleaned.empty:
        raise ValueError("Cleaning removed every row; check data quality and outlier ranges.")
    if not set(cleaned["Parking"].unique()).issubset({"Yes", "No"}):
        invalid_values = sorted(set(cleaned["Parking"].unique()) - {"Yes", "No"})
        raise ValueError(f"Parking values must be Yes/No; found: {invalid_values}")
    return cleaned.reset_index(drop=True)


def encode_features(data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """One-hot encode Location, map Parking to 1/0, and separate Price."""
    missing_columns = sorted(set(EXPECTED_COLUMNS) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Data is missing required columns: {missing_columns}")
    features = data[FEATURE_COLUMNS].copy()
    features["Parking"] = features["Parking"].map({"Yes": 1, "No": 0})
    if features["Parking"].isna().any():
        raise ValueError("Parking values must be Yes or No.")
    features = pd.get_dummies(features, columns=["Location"], drop_first=True, dtype=float)
    target = pd.to_numeric(data["Price"], errors="coerce")
    if target.isna().any():
        raise ValueError("Price must contain only numeric values.")
    return features.astype(float), target.astype(float)


def split_and_scale(
    features: pd.DataFrame, target: pd.Series, test_size: float = 0.2, random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, StandardScaler]:
    """Split data reproducibly and scale features using training data only."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be greater than 0 and less than 1.")
    if len(features) != len(target):
        raise ValueError("Features and target must have the same number of rows.")
    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=test_size, random_state=random_state
    )
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=features.columns, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=features.columns, index=X_test.index
    )
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def save_artifacts(
    model,
    scaler: StandardScaler,
    columns,
    metrics: Dict[str, object],
    output_dir: Path = PROJECT_ROOT / "models",
) -> None:
    """Persist the chosen estimator, scaler, feature names, and metrics."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / "model.pkl")
    joblib.dump(scaler, output_dir / "scaler.pkl")
    joblib.dump(list(columns), output_dir / "columns.pkl")
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, indent=2)
