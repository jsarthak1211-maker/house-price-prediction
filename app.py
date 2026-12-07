"""Streamlit interface for estimating a house's price in Indian rupees."""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "model.pkl"
SCALER_PATH = ROOT / "models" / "scaler.pkl"
COLUMNS_PATH = ROOT / "models" / "columns.pkl"
METRICS_PATH = ROOT / "models" / "metrics.json"


@st.cache_resource
def load_model_artifacts():
    """Load trained artifacts once per Streamlit process."""
    missing = [path.name for path in (MODEL_PATH, SCALER_PATH, COLUMNS_PATH) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing model files: {', '.join(missing)}. Run "
            "'python generate_data.py' and 'python -m src.train' first."
        )
    return (
        joblib.load(MODEL_PATH),
        joblib.load(SCALER_PATH),
        joblib.load(COLUMNS_PATH),
    )


def format_price(price_lakh: float) -> str:
    """Format a prediction as ₹ Lakh or ₹ Crore."""
    if price_lakh >= 100:
        return f"₹ {price_lakh / 100:,.2f} Cr"
    return f"₹ {price_lakh:,.2f} Lakh"


def make_input_row(area, bedrooms, bathrooms, location, age, parking, columns):
    """Build and align a single raw house input with the training feature schema."""
    if area <= 0:
        raise ValueError("Area must be positive")
    if age < 0:
        raise ValueError("Age cannot be negative")
    if bedrooms < 1:
        raise ValueError("Bedrooms must be at least 1")
    if bathrooms < 1:
        raise ValueError("Bathrooms must be at least 1")
    if parking not in {"Yes", "No"}:
        raise ValueError("Parking must be Yes or No")
    location_features = {
        column: float(column == f"Location_{location}")
        for column in columns
        if column.startswith("Location_")
    }
    row = pd.DataFrame(
        [
            {
                "Area": area,
                "Bedrooms": bedrooms,
                "Bathrooms": bathrooms,
                "Age": age,
                "Parking": 1 if parking == "Yes" else 0,
                **location_features,
            }
        ]
    )
    return row.reindex(columns=columns, fill_value=0.0)


def main() -> None:
    """Render the prediction form and show a graceful message for missing artifacts."""
    st.set_page_config(page_title="House Price Prediction", page_icon="🏠", layout="wide")
    st.title("🏠 House Price Prediction App")
    st.caption("Estimate a property's market price from its features. Predictions are in Indian rupees.")
    try:
        model, scaler, columns = load_model_artifacts()
    except (OSError, ValueError, ImportError) as error:
        st.error(f"Could not load the trained model: {error}")
        st.info("From the project directory, run: `python generate_data.py` then `python -m src.train`.")
        return

    with st.sidebar:
        st.header("About this model")
        st.warning(
            "Demo uses synthetic data — predictions are illustrative, "
            "not real-market valuations."
        )
        st.write("The app compares Linear Regression, Ridge, Random Forest, and Gradient Boosting.")
        if METRICS_PATH.is_file():
            try:
                metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
                st.metric("Selected model", metrics.get("best_model", "Unknown"))
                st.metric("Test-set R²", f"{metrics.get('best_r2', 0.0):.3f}")
                st.caption("Model scores are dataset-specific and not a valuation guarantee.")
            except (OSError, json.JSONDecodeError) as error:
                st.warning(f"Model metrics could not be read: {error}")
        st.caption("Synthetic demonstration data; validate against local market data before real use.")

    with st.form("prediction_form"):
        left, right = st.columns(2)
        with left:
            st.subheader("Property details")
            area = st.number_input("Area (sq. ft.)", min_value=100, max_value=20000, value=1400, step=50)
            bedrooms = st.number_input("Bedrooms", min_value=1, max_value=20, value=3, step=1)
            bathrooms = st.number_input("Bathrooms", min_value=1, max_value=20, value=2, step=1)
        with right:
            st.subheader("Location and amenities")
            location = st.selectbox(
                "Location",
                ["Whitefield", "Indiranagar", "Koramangala", "HSR Layout", "Jayanagar"],
            )
            age = st.number_input("Property age (years)", min_value=0, max_value=150, value=8, step=1)
            parking = st.selectbox("Parking available", ["Yes", "No"])
        submitted = st.form_submit_button("Predict house price", type="primary", use_container_width=True)

    if submitted:
        try:
            if area <= 0 or bedrooms <= 0 or bathrooms <= 0 or age < 0:
                raise ValueError("Enter positive area and room counts, and a non-negative property age.")
            raw_input = make_input_row(area, bedrooms, bathrooms, location, age, parking, columns)
            scaled_input = pd.DataFrame(scaler.transform(raw_input), columns=columns)
            predicted_price = float(model.predict(scaled_input)[0])
            if not pd.notna(predicted_price) or predicted_price <= 0:
                raise ValueError("The model returned an invalid price. Check the property details.")
            st.success(f"Estimated price: **{format_price(predicted_price)}**")
            st.caption("This estimate is for informational purposes only.")
        except (ValueError, TypeError, ArithmeticError) as error:
            st.error(f"Unable to predict: {error}")


if __name__ == "__main__":
    main()
