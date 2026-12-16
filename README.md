# HomeValue – House Price Prediction

A full-stack machine learning app that estimates house prices. A Lasso regression model, trained on the Kaggle [House Sales dataset](https://www.kaggle.com/datasets/shree1992/housedata), is served by a Flask REST API and used through a responsive web interface.

**Live demo:** https://miniproject1-y5dx.onrender.com
*(The backend runs on a free tier and sleeps when idle, so the first prediction can take up to a minute.)*

> **Disclaimer:** the dataset contains 2014 sales records. Predictions reflect historical patterns and are not current market valuations.

## Features

- Predicts a house price from property details, condition, location and sale date
- City and ZIP dropdowns filled from the trained model through the API
- Input validation on both the frontend and the backend, with clear error messages
- Unknown cities or ZIP codes are rejected instead of silently giving a misleading price
- Responsive design for desktop, tablet and mobile

## Tech stack

| Layer | Tools |
|---|---|
| Machine learning | Python, pandas, scikit-learn (Pipeline, ColumnTransformer, Lasso, GridSearchCV), joblib |
| Backend | Flask, Flask-CORS, Gunicorn |
| Frontend | HTML, CSS, vanilla JavaScript |
| Deployment | GitHub, Render (web service + static site) |

## The model

- **Algorithm:** Lasso regression, tuned with 5-fold cross-validation on MAE
- **Preprocessing:** one-hot encoding for `city` and `statezip`, standard scaling for numeric features, all inside one scikit-learn `Pipeline` so inference matches training
- **Input features:** `bedrooms`, `bathrooms`, `sqft_lot`, `floors`, `waterfront`, `view`, `condition`, `sqft_above`, `sqft_basement`, `yr_built`, `yr_renovated`, `city`, `statezip`, `Month`, `Day`, `DayOfWeek`
- - **Test performance:** MAE ≈ $108,551, R² ≈ 0.77 (5-fold CV MAE ≈ $101,850)

## Project structure

```
house-project/
├── backend/
│   ├── app.py                      # Flask API
│   ├── requirements.txt
│   ├── build_options.py            # optional: builds the city -> ZIP map from data.csv
│   └── model/
│       └── model_pipeline.joblib   # trained pipeline (preprocessing + Lasso)
└── frontend/
    ├── index.html
    ├── style.css
    └── script.js
```

## Run locally

**Backend** (from the `backend` folder):
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows. On Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py                   # http://127.0.0.1:5000
```

**Frontend** (from the `frontend` folder, in a second terminal):
```bash
python -m http.server 5500      # open http://127.0.0.1:5500
```

*Optional:* run `python build_options.py path/to/data.csv` once from `backend/` to filter ZIP codes by the selected city.

## API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Checks that the API is running and the model is loaded |
| GET | `/api/options` | Returns valid cities and ZIP codes |
| POST | `/api/predict` | Returns the predicted price |

**Example request**
```bash
curl -X POST http://127.0.0.1:5000/api/predict -H "Content-Type: application/json" -d '{
  "bedrooms": 3, "bathrooms": 2, "floors": 1, "sqft_above": 1500, "sqft_basement": 500,
  "sqft_lot": 7000, "waterfront": 0, "view": 0, "condition": 3, "yr_built": 1990,
  "yr_renovated": 0, "Month": 6, "Day": 15, "DayOfWeek": 0,
  "city": "Seattle", "statezip": "WA 98103"
}'
```

**Response**
```json
{ "success": true, "predicted_price": 640221, "currency": "USD" }
```

**Validation error (HTTP 422)**
```json
{
  "success": false,
  "error": "Invalid input.",
  "details": { "city": "'Atlantis' was not in the training data. Use /api/options." }
}
```

## Deployment

- **Backend:** Render web service, root directory `house-project/backend`, build command `pip install -r requirements.txt`, start command `gunicorn app:app`. Environment variable `FRONTEND_ORIGIN` holds the frontend's URL for CORS.
- **Frontend:** Render static site, root directory `house-project/frontend`. `API_BASE` in `script.js` uses the local API on localhost and the Render API otherwise.

## Updating the model

1. Save the new fitted pipeline as `backend/model/model_pipeline.joblib`, using the same scikit-learn version as in `requirements.txt`.
2. Test locally, then `git add`, commit and push. Render redeploys automatically.

## Future improvements

- Compare Ridge, Random Forest, Gradient Boosting and CatBoost with cross-validation
- Add error analysis and feature importance to the project
- Show a price range instead of a single value

## Author

Nithish
