"""Tests for dataset preprocessing behavior."""

import pandas as pd
import pytest

from src.preprocess import clean_data, encode_features, split_and_scale


def sample_data():
    """Return a compact dataset that exercises both parking and locations."""
    return pd.DataFrame(
        {
            "Area": [900, 1100, 1250, 1400, 1600, 1800],
            "Bedrooms": [2, 2, 3, 3, 3, 4],
            "Bathrooms": [1, 2, 2, 2, 3, 3],
            "Location": ["Rural", "Suburb", "Downtown", "Suburb", "Waterfront", "Rural"],
            "Age": [5, 10, 4, 8, 2, 12],
            "Parking": ["Yes", "No", "Yes", "No", "Yes", "Yes"],
            "Price": [55.0, 60.0, 100.0, 75.0, 140.0, 85.0],
        }
    )


def test_clean_data_fills_missing_and_removes_duplicates():
    """Missing numeric values are filled and duplicate rows are discarded."""
    data = sample_data()
    data.loc[0, "Area"] = None
    data = pd.concat([data, data.iloc[[1]]], ignore_index=True)
    cleaned = clean_data(data)
    assert cleaned["Area"].isna().sum() == 0
    assert len(cleaned) == 6


def test_encode_features_drops_reference_location_and_maps_parking():
    """Location is one-hot encoded without a reference category; Parking becomes 0/1."""
    features, target = encode_features(clean_data(sample_data()))
    location_columns = [column for column in features if column.startswith("Location_")]
    assert len(location_columns) == 3
    assert set(features["Parking"].unique()).issubset({0.0, 1.0})
    assert len(target) == len(features)


def test_split_and_scale_is_reproducible_and_preserves_feature_names():
    """The fixed random seed yields equal splits and feature names remain aligned."""
    features, target = encode_features(clean_data(sample_data()))
    first = split_and_scale(features, target, test_size=0.33, random_state=42)
    second = split_and_scale(features, target, test_size=0.33, random_state=42)
    pd.testing.assert_frame_equal(first[0], second[0])
    assert list(first[0].columns) == list(features.columns)
    assert first[0].shape[1] == first[1].shape[1]


def test_invalid_parking_is_reported():
    """Unexpected parking categories fail explicitly rather than becoming NaN features."""
    data = sample_data()
    data.loc[0, "Parking"] = "Sometimes"
    with pytest.raises(ValueError, match="Parking values"):
        clean_data(data)
