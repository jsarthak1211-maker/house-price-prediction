"""Generate a reproducible synthetic house-price dataset."""

from pathlib import Path

import numpy as np
import pandas as pd


np.random.seed(42)

SEED = 42
ROW_COUNT = 500
OUTPUT_PATH = Path(__file__).resolve().parent / "data" / "house_data.csv"


def generate_data(row_count: int = ROW_COUNT, seed: int = SEED) -> pd.DataFrame:
    """Create Bengaluru listings with reproducible prices and proportional noise."""
    np.random.seed(seed)
    locations = np.array(
        ["Whitefield", "Indiranagar", "Koramangala", "HSR Layout", "Jayanagar"]
    )
    location = np.random.choice(locations, size=row_count)
    area = np.random.randint(600, 3501, size=row_count)
    bedrooms = np.clip(
        np.rint(area / 700 + np.random.normal(0, 0.8, row_count)), 1, 5
    ).astype(int)
    bathrooms = np.clip(
        np.rint(bedrooms / 1.6 + np.random.normal(0, 0.55, row_count)), 1, 4
    ).astype(int)
    age = np.random.randint(0, 41, size=row_count)
    parking = np.random.choice(["Yes", "No"], size=row_count, p=[0.72, 0.28])
    loc_bonus = pd.Series(location).map(
        {
            "Whitefield": 1.00,
            "Indiranagar": 1.15,
            "Koramangala": 1.12,
            "HSR Layout": 1.05,
            "Jayanagar": 0.95,
        }
    ).to_numpy()
    park_bonus = np.where(parking == "Yes", 3.0, 0.0)
    base = (
        10.0
        + area * 0.032
        + bedrooms * 2.5
        + bathrooms * 1.5
        - age * 0.07
    )
    raw_price = (base * loc_bonus) + park_bonus
    noise = np.random.normal(0, raw_price * 0.18)
    price = np.round(np.clip(raw_price + noise, 30, 180), 2)
    return pd.DataFrame(
        {
            "Area": area,
            "Bedrooms": bedrooms,
            "Bathrooms": bathrooms,
            "Location": location,
            "Age": age,
            "Parking": parking,
            "Price": price,
        }
    )


if __name__ == "__main__":
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    dataset = generate_data()
    dataset.to_csv(OUTPUT_PATH, index=False)
    print(f"Generated {len(dataset)} rows at {OUTPUT_PATH}")
    print(f"Shape: {dataset.shape}")
    print(dataset.head(3).to_string(index=False))
