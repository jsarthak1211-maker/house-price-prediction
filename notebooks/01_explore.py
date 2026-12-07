"""Print basic shape, schema, descriptive statistics, and missing values."""

from pathlib import Path

import pandas as pd


DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "house_data.csv"


def main() -> None:
    """Load and display a first-pass inspection of the dataset."""
    data = pd.read_csv(DATA_PATH)
    print("Shape:", data.shape)
    print("\nData types and non-null counts:")
    data.info()
    print("\nDescriptive statistics:")
    print(data.describe(include="all").to_string())
    print("\nMissing values by column:")
    print(data.isna().sum().to_string())


if __name__ == "__main__":
    main()
