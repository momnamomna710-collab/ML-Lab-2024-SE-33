# Lab 07 · Used Car Price Estimator (FastAPI + front end)

Serves the **Lab 06 full multiple linear regression model** (Age, KM_k, CNG, one-hot Model; six popular cars).

## Step 1 · Requirement → implementation map

| # | Requirement | Where it is satisfied |
|---|---|---|
| 1 | Save the model created in Lab 6 | `train_model.py` reproduces Lab 06 Tasks 4–6 (same filters, `get_dummies(drop_first=True)`, 80/20 split, `random_state=42`) and saves `model/car_price_model.joblib` (the scikit-learn model) and `model/model_params.json` (same intercept + coefficients, used by the API) |
| 2 | Small front end | `static/index.html`: form (model, year, km, fuel), result card, loading / empty / error states, session history |
| 3 | FastAPI | `app/main.py`: `GET /api/health`, `GET /api/options`, `POST /api/predict`, `GET /` (UI), `GET /docs` (Swagger) |
| 4 | Use model to return predictions on the front end | UI calls `POST /api/predict`; `app/model_service.py` encodes input exactly like Lab 06 Task 7c and applies the saved coefficients |
| 5 | Deploy application and model on a server | `render.yaml`, `Procfile`, `requirements.txt` |
| 6 | Submit URL and all code | Public URL + GitHub repo (must include the `model/` files) |
| 7 | Validation, errors, status codes | `app/schemas.py` (422), 503 if model missing, 200 on success |
| 8 | Verification | `smoke_test.py` (works on local OR deployed URL), `tests/` |

## Step 2 · Ambiguities and assumptions

1. The lab manual gives no endpoint names or UI spec. The endpoints above are my choice.
2. Model used = Lab 06 Task 6 full model, not the two-feature Corolla model.
3. `Age` reference year is recovered from your CSV (`Age + Year`) and stored, so the API matches training.
4. Inputs are limited to the training range (years 2005–2018, 1,000–300,000 km); anything else gets HTTP 422.
5. Linear regression can give tiny/negative prices for very old, high-km cars. The API floors at 0.5 lakh and shows a warning.
6. The server reads `model_params.json`, so it needs **no scikit-learn / pandas**. This avoids version-mismatch errors and makes the deploy build fast. The `.joblib` is still saved as the lab's "saved model".

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -r requirements-train.txt

# put pakistan_used_cars_clean.csv in this folder, then:
python train_model.py                     # creates the 3 files in model/

uvicorn app.main:app --reload             # http://127.0.0.1:8000   (docs: /docs)

# in a second terminal:
python smoke_test.py http://127.0.0.1:8000
pytest -q
```

## Deploy on Render

1. Push this folder to a public GitHub repo. **Commit everything inside `model/`** (`car_price_model.joblib`, `model_params.json`, `metrics.json`). They are not git-ignored.
2. render.com → New → Web Service → connect the repo (it reads `render.yaml`).
3. When live, run: `python smoke_test.py https://<your-name>.onrender.com`. All lines must say PASS.

Free instances sleep when idle: the first request after a break takes ~30–60 s. Open the URL once before your demo.

## Verification checklist

- [ ] `python train_model.py` prints metrics (about MAE 1.24, R² 0.90 if your data matches the notebook)
- [ ] `model/` contains the three files
- [ ] `smoke_test.py` prints `ALL CHECKS PASSED` locally
- [ ] `pytest -q` passes (includes a check that the API gives the same numbers as the saved scikit-learn model)
- [ ] UI: 2016 Civic, 60,000 km, Petrol → about 16.6 lakh (matches your notebook's T7c)
- [ ] UI: year 1999 or km 5 → inline error, nothing sent
- [ ] `smoke_test.py` on the deployed URL passes
- [ ] Deployed URL opens on your phone

## Submit

Public URL + GitHub repo link + zip of this folder.
