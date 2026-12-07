"""Tests for input validation and user-facing price formatting."""

import pytest

from app import format_price, load_model_artifacts, make_input_row


def _cols():
    """Load the model feature schema used by the prediction form."""
    _, _, cols = load_model_artifacts()
    return cols


def test_negative_age_rejected():
    """Negative property ages are rejected by the input builder."""
    with pytest.raises(ValueError, match="Age"):
        make_input_row(1500, 3, 2, "Whitefield", -5, "Yes", _cols())


def test_zero_area_rejected():
    """A zero-area property is rejected by the input builder."""
    with pytest.raises(ValueError, match="Area"):
        make_input_row(0, 3, 2, "Whitefield", 5, "Yes", _cols())


def test_unknown_location_no_crash():
    """An unseen location uses zero-valued known-category flags without new columns."""
    row = make_input_row(1500, 3, 2, "Moon", 5, "Yes", _cols())
    assert not any(column == "Location_Moon" for column in row.columns)
    assert row.shape[1] == len(_cols())


def test_price_format_lakh():
    """Prices below one crore are displayed in lakh."""
    assert "Lakh" in format_price(75.0)


def test_price_format_crore():
    """Prices at or above one crore are displayed in crore."""
    assert "Cr" in format_price(150.0)
