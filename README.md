# House Price Prediction App

[Open the live Streamlit app](https://house-price-prediction-b7wszrtmgkhv6dv74aflti.streamlit.app/)

> ⚠️ **Synthetic demo data.** This project trains on generated data
> with a realistic noise model (≈18%). The reported R² reflects
> synthetic-data performance, not real-market accuracy. On real
> housing data, expect R² ≈ 0.75–0.88.

An end-to-end Streamlit demonstration that estimates residential property prices in ₹ Lakh. It generates a reproducible synthetic dataset, cleans and encodes the data, compares four regression models, saves the best model, and provides an interactive prediction form.

> **Important:** The bundled data is synthetic and the app is an educational example, not a financial or real-estate valuation service.

## Screenshots

Exploratory charts are generated in `screenshots/` by the EDA and evaluation scripts. Run the steps below to create them. The charts include price distribution, area/price, location/price, bedrooms/price, age/price, numeric correlation, parking/price, actual versus predicted values, residuals, and feature importance.

> Charts generated locally; run `python -m src.evaluate` to reproduce.

## Project structure

```text
house-price-prediction/
├── data/house_data.csv
├── models/model.pkl, scaler.pkl, columns.pkl, metrics.json
├── notebooks/01_explore.py, 02_eda.py
├── screenshots/
├── src/preprocess.py, train.py, evaluate.py
├── tests/test_preprocess.py, test_model.py, test_inputs.py
├── app.py
├── generate_data.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Run locally

Python 3.9 or newer is required.

```bash
cd house-price-prediction
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
python -m pip install -r requirements.txt
python generate_data.py
python notebooks/01_explore.py
python notebooks/02_eda.py
python -m src.train
python -m src.evaluate
streamlit run app.py
```

The app loads the saved model, scaler, and feature column list. If the artifacts are missing, it displays setup instructions rather than crashing.

## Tests

```bash
pytest -q
```

Tests cover data cleanup and encoding, deterministic scaling/splitting, model training and artifact persistence, parking/location form mapping, and lakh/crore formatting.

## Model performance

Training compares Linear Regression, Ridge, Random Forest, and Gradient Boosting using a fixed 80/20 train/test split (seed 42). The winner is selected by highest test-set R². Metrics for all models, including MAE, MSE, RMSE and R², and the dataset's locations and price range are written to `models/metrics.json`.

The synthetic target is generated from area, bedrooms, bathrooms, location, age, parking, and bounded random noise to provide a learnable demonstration. Actual scores can vary if the generator or data is changed. Do not interpret synthetic-data scores as evidence of real-world accuracy.

## Deployment to Streamlit Community Cloud

1. Create a GitHub repository, then from the parent directory of `house-price-prediction`, run:

   ```bash
   cd house-price-prediction
   git init
   git add .
   git commit -m "Build house price prediction app"
   git branch -M main
   git remote add origin https://github.com/<your-user>/<your-repository>.git
   git push -u origin main
   ```

   Replace the remote URL with your own GitHub repository.
2. Visit [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Choose **Create app**, select the repository and branch, and set the main file to `app.py`.
4. Deploy. The checked-in `models/` artifacts make the app available immediately. To regenerate data and artifacts after updating code, run `python generate_data.py` and `python -m src.train` locally, then commit and push those changes.
5. Keep `requirements.txt` at the repository root and use Python 3.9+ in the app settings.

## Future work

- Replace synthetic examples with a licensed, validated local housing dataset.
- Add geographic data validation, robust model validation, and uncertainty estimates.
- Track model versions and retraining data; monitor drift and prediction quality.
- Add user authentication and an auditable prediction history if the app becomes a production service.
