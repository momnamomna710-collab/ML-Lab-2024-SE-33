"""
Lab 07 - Step 1: train and SAVE the Lab 06 model.

This reproduces Task 4, Task 5 and Task 6 of Lab 06 exactly (same filters,
same one-hot encoding, same 80/20 split with random_state=42, same
LinearRegression "full model"), then saves everything the API needs
into model/car_price_model.joblib.

Usage:
    python train_model.py                              # expects pakistan_used_cars_clean.csv here
    python train_model.py --csv path/to/file.csv
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

OUT_DIR = Path(__file__).parent / "model"
POPULAR_MODELS = ["Mehran VXR", "Alto", "Cultus VXR", "City IVTEC", "Civic", "Corolla GLI"]


def build_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Task 4a: the six popular cars, cleaned exactly as in the notebook."""
    cars = df.copy()
    cars["Model"] = cars["Model"].replace("Civic VTi Oriel Prosmatec", "Civic")
    cars = cars[
        (cars["Model"].isin(POPULAR_MODELS))
        & (cars["Transaction Type"] == "Cash")
        & (cars["Year"].between(2005, 2018))
        & (cars["Fuel"].isin(["Petrol", "CNG"]))
        & (cars["Price_lakh"].between(1, 40))
        & (cars["KMs Driven"].between(1000, 300000))
    ].copy()
    cars["KM_k"] = cars["KMs Driven"] / 1000.0
    cars["CNG"] = (cars["Fuel"] == "CNG").astype(int)
    return cars


def main(csv_path: str) -> None:
    df = pd.read_csv(csv_path)
    cars = build_dataset(df)
    print("Dataset shape after filters:", cars.shape)

    # The notebook's `Age` column was computed against some reference year.
    # Recover it from the data (Age + Year is constant) so the API computes
    # Age for new cars in exactly the same way.
    reference_year = int((cars["Age"] + cars["Year"]).mode().iloc[0])
    print("Reference year used for Age (Age + Year):", reference_year)

    # Task 5a / 5c
    X = pd.get_dummies(
        cars[["Age", "KM_k", "CNG", "Model"]],
        columns=["Model"], drop_first=True, dtype=int,
    )
    y = cars["Price_lakh"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Task 6a: the full model
    model = LinearRegression().fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "mae": float(mean_absolute_error(y_test, pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
        "r2": float(r2_score(y_test, pred)),
    }
    print("Test metrics:", json.dumps(metrics, indent=2))
    print("Intercept:", round(model.intercept_, 4))
    for name, coef in zip(X.columns, model.coef_):
        print(f"  {name}: {coef:.4f}")

    bundle = {
        "model": model,
        "feature_columns": list(X.columns),   # order the model expects
        "car_models": sorted(POPULAR_MODELS),
        "fuels": ["Petrol", "CNG"],
        "reference_year": reference_year,
        "year_range": [2005, 2018],
        "km_range": [1000, 300000],
        "median_price_lakh": cars.groupby("Model")["Price_lakh"].median().round(2).to_dict(),
        "metrics": metrics,
        "sklearn_version": sklearn.__version__,
    }
    OUT_DIR.mkdir(exist_ok=True)
    # 1) The real scikit-learn model (the "saved Lab 6 model")
    joblib.dump(bundle, OUT_DIR / "car_price_model.joblib")
    # 2) Portable copy used by the API: plain numbers, no scikit-learn needed
    #    on the server, so there can never be a library-version mismatch.
    params = {k: v for k, v in bundle.items() if k not in ("model", "sklearn_version")}
    params["intercept"] = float(model.intercept_)
    params["coefficients"] = [float(c) for c in model.coef_]
    (OUT_DIR / "model_params.json").write_text(json.dumps(params, indent=2))
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Saved ->", OUT_DIR / "car_price_model.joblib")
    print("Saved ->", OUT_DIR / "model_params.json   (used by the API)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="pakistan_used_cars_clean.csv")
    main(ap.parse_args().csv)
