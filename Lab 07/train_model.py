import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

DATA_FILE = Path("pakistan_used_cars_clean.csv")
MODEL_DIR = Path("model")
MODEL_DIR.mkdir(exist_ok=True)

POPULAR_MODELS = [
    "Mehran VXR",
    "Alto",
    "Cultus VXR",
    "City IVTEC",
    "Civic",
    "Corolla GLI",
]


def main() -> None:
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Could not find '{DATA_FILE}'. Place pakistan_used_cars_clean.csv in the Lab07 folder."
        )

    df = pd.read_csv(DATA_FILE)
    df["Model"] = df["Model"].replace("Civic VTi Oriel Prosmatec", "Civic")

    cars = df[
        (df["Model"].isin(POPULAR_MODELS))
        & (df["Transaction Type"] == "Cash")
        & (df["Year"].between(2005, 2018))
        & (df["Fuel"].isin(["Petrol", "CNG"]))
        & (df["Price_lakh"].between(1, 40))
        & (df["KMs Driven"].between(1000, 300000))
    ].copy()

    cars["KM_k"] = cars["KMs Driven"] / 1000.0
    cars["CNG"] = (cars["Fuel"] == "CNG").astype(int)

    feature_input_df = cars[["Age", "KM_k", "CNG", "Model"]]
    X = pd.get_dummies(feature_input_df, columns=["Model"], drop_first=True, dtype=int)
    y = cars["Price_lakh"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mae = float(mean_absolute_error(y_test, preds))
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    r2 = float(r2_score(y_test, preds))

    joblib.dump(model, MODEL_DIR / "car_price_model.joblib")

    coef_map = {
        col: round(float(coef), 4)
        for col, coef in zip(X.columns, model.coef_)
    }

    meta = {
        "model_name": "Lab 06 Multiple Linear Regression (6 Popular Cars)",
        "algorithm": "LinearRegression (Ordinary Least Squares)",
        "random_state": 42,
        "test_size": 0.2,
        "dataset_rows": int(len(cars)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "supported_models": POPULAR_MODELS,
        "baseline_model": "Alto",
        "supported_fuels": ["Petrol", "CNG"],
        "feature_columns": list(X.columns),
        "intercept": round(float(model.intercept_), 4),
        "coefficients": coef_map,
        "metrics": {
            "test_mae_lakh": round(mae, 4),
            "test_rmse_lakh": round(rmse, 4),
            "test_r2": round(r2, 4),
        },
    }

    with open(MODEL_DIR / "model_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("Model saved successfully to:", MODEL_DIR.resolve())
    print(f"Test MAE: {mae:.4f} Lakh | Test RMSE: {rmse:.4f} Lakh | Test R2: {r2:.4f}")


if __name__ == "__main__":
    main()
