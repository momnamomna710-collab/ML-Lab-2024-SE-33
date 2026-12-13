import json
from pathlib import Path
from typing import Literal
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "car_price_model.joblib"
META_PATH = BASE_DIR / "model" / "model_meta.json"
INDEX_HTML = BASE_DIR / "static" / "index.html"

app = FastAPI(
    title="Pakistan Used Car Price Predictor API (Lab 07)",
    description="FastAPI service serving the Lab 06 Multiple Linear Regression model.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")

if not MODEL_PATH.exists() or not META_PATH.exists():
    raise RuntimeError(
        "Saved model artifacts not found. Run `python train_model.py` first."
    )

model = joblib.load(MODEL_PATH)
with open(META_PATH, "r", encoding="utf-8") as f:
    meta = json.load(f)

FEATURE_COLUMNS: list[str] = meta["feature_columns"]


class PredictionRequest(BaseModel):
    car_model: Literal[
        "Mehran VXR",
        "Alto",
        "Cultus VXR",
        "City IVTEC",
        "Civic",
        "Corolla GLI",
    ] = Field(..., description="Selected car model")
    age: float = Field(..., ge=0, le=35, description="Car age in years")
    kms_driven: float = Field(
        ..., ge=0, le=500000, description="Total distance driven in kilometers"
    )
    fuel: Literal["Petrol", "CNG"] = Field(..., description="Fuel type")


class PredictionResponse(BaseModel):
    predicted_price_lakh: float
    estimated_price_pkr: int
    km_k: float
    cng_flag: int
    inputs_echo: dict


@app.get("/")
def serve_frontend() -> FileResponse:
    if not INDEX_HTML.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(INDEX_HTML)


@app.get("/health")
def health_check() -> dict:
    return {"status": "ok", "model_loaded": True}


@app.get("/model-info")
def get_model_info() -> dict:
    return meta


@app.post("/predict", response_model=PredictionResponse)
def predict_price(payload: PredictionRequest) -> PredictionResponse:
    km_k = round(payload.kms_driven / 1000.0, 3)
    cng_flag = 1 if payload.fuel == "CNG" else 0

    row = {col: 0.0 for col in FEATURE_COLUMNS}
    if "Age" in row:
        row["Age"] = float(payload.age)
    if "KM_k" in row:
        row["KM_k"] = float(km_k)
    if "CNG" in row:
        row["CNG"] = float(cng_flag)

    dummy_col = f"Model_{payload.car_model}"
    if dummy_col in row:
        row[dummy_col] = 1.0

    X_input = pd.DataFrame([row], columns=FEATURE_COLUMNS)
    raw_pred = float(model.predict(X_input)[0])
    predicted_lakh = round(max(0.5, raw_pred), 2)
    estimated_pkr = int(round(predicted_lakh * 100_000))

    return PredictionResponse(
        predicted_price_lakh=predicted_lakh,
        estimated_price_pkr=estimated_pkr,
        km_k=km_k,
        cng_flag=cng_flag,
        inputs_echo={
            "car_model": payload.car_model,
            "age": payload.age,
            "kms_driven": payload.kms_driven,
            "fuel": payload.fuel,
        },
    )
