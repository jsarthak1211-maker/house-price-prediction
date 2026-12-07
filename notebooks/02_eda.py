"""Create seven exploratory charts and summarize five dataset insights."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "house_data.csv"
OUTPUT_DIR = ROOT / "screenshots"


def main() -> None:
    """Save reproducible EDA charts and print concise findings."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(DATA_PATH)
    sns.set_theme(style="whitegrid", palette="deep")

    chart_jobs = [
        ("01_price_distribution.png", lambda ax: sns.histplot(data=data, x="Price", kde=True, ax=ax)),
        ("02_area_vs_price.png", lambda ax: sns.scatterplot(data=data, x="Area", y="Price", hue="Location", ax=ax)),
        ("03_price_by_location.png", lambda ax: sns.boxplot(data=data, x="Location", y="Price", ax=ax)),
        ("04_bedrooms_vs_price.png", lambda ax: sns.boxplot(data=data, x="Bedrooms", y="Price", ax=ax)),
        ("05_age_vs_price.png", lambda ax: sns.scatterplot(data=data, x="Age", y="Price", hue="Parking", ax=ax)),
        ("06_numeric_correlation.png", lambda ax: sns.heatmap(data.select_dtypes("number").corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)),
        ("07_parking_price.png", lambda ax: sns.barplot(data=data, x="Parking", y="Price", errorbar=None, ax=ax)),
    ]

    for filename, draw_chart in chart_jobs:
        figure, axis = plt.subplots(figsize=(9, 5))
        draw_chart(axis)
        axis.set_title(filename.removesuffix(".png").replace("_", " ").title())
        figure.tight_layout()
        figure.savefig(OUTPUT_DIR / filename, dpi=140)
        plt.close(figure)
        print(f"Saved {OUTPUT_DIR / filename}")

    location_means = data.groupby("Location")["Price"].mean().sort_values(ascending=False)
    area_price_corr = data["Area"].corr(data["Price"])
    age_price_corr = data["Age"].corr(data["Price"])
    bedroom_means = data.groupby("Bedrooms")["Price"].mean()
    parking_means = data.groupby("Parking")["Price"].mean()
    insights = [
        f"Mean asking price is INR {data['Price'].mean():.1f} lakh; the median is INR {data['Price'].median():.1f} lakh.",
        f"Area and price are positively correlated (Pearson r = {area_price_corr:.2f}).",
        f"Average price varies by location; {location_means.index[0]} is highest at INR {location_means.iloc[0]:.1f} lakh.",
        f"Age and price are correlated at r = {age_price_corr:.2f}; older homes generally list for less.",
        f"Parking-Yes listings average INR {parking_means.get('Yes', float('nan')):.1f} lakh; bedroom-group mean range is INR {bedroom_means.min():.1f}-{bedroom_means.max():.1f} lakh.",
    ]
    print("\nFive insights:")
    for number, insight in enumerate(insights, start=1):
        print(f"{number}. {insight}")


if __name__ == "__main__":
    main()
