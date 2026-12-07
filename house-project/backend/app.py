"""HomeValue backend: a small Flask API that serves your trained Lasso pipeline.

The saved pipeline already contains the preprocessing (OneHotEncoder + StandardScaler)
and the Lasso model, so predict() receives raw values exactly like at training time.
"""
import calendar
import json
import logging
import math
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model" / "model_pipeline.joblib"
OPTIONS_PATH = BASE_DIR / "model" / "options.json"  # optional city -> ZIP map

logging.basicConfig(level=logging.INFO)
app = Flask(__name__)

# Allow the local frontend (any localhost port, or index.html opened as file://).
import os

ALLOWED_ORIGINS = [r"http://localhost:\d+", r"http://127\.0\.0\.1:\d+"]
if os.getenv("FRONTEND_ORIGIN"):          # set this on Render later
    ALLOWED_ORIGINS.append(os.getenv("FRONTEND_ORIGIN"))
CORS(app, resources={r"/api/*": {"origins": ALLOWED_ORIGINS}})

# ---------- Load the model ONCE at startup (never retrained here) ----------
try:
    pipeline = joblib.load(MODEL_PATH)
    FEATURES = list(pipeline.feature_names_in_)          # exact training column order
    encoder = pipeline.named_steps["preprocessor"].named_transformers_["categories"]
    CATEGORIES = {n: [str(c) for c in cats]               # valid city / statezip values
                  for n, cats in zip(encoder.feature_names_in_, encoder.categories_)}
    logging.info("Model loaded. Features: %s", FEATURES)
except Exception:
    logging.exception("Could not load model")
    pipeline, FEATURES, CATEGORIES = None, [], {}

ZIPS_BY_CITY = None
if OPTIONS_PATH.exists():
    raw = json.loads(OPTIONS_PATH.read_text()).get("zips_by_city", {})
    # keep only values the model actually knows
    ZIPS_BY_CITY = {c: [z for z in zs if z in CATEGORIES.get("statezip", [])]
                    for c, zs in raw.items() if c in CATEGORIES.get("city", [])}

# ---------- Validation rules: name -> (must_be_whole_number, min, max) ----------
RULES = {
    "bedrooms": (True, 0, 10), "bathrooms": (False, 0, 8), "floors": (False, 1, 3.5),
    "sqft_above": (True, 300, 10000), "sqft_basement": (True, 0, 5000),
    "sqft_lot": (True, 500, 1_100_000), "waterfront": (True, 0, 1),
    "view": (True, 0, 4), "condition": (True, 1, 5),
    "yr_built": (True, 1900, 2014), "yr_renovated": (True, 0, 2014),  # 0 = never renovated
    "Month": (True, 1, 12), "Day": (True, 1, 31), "DayOfWeek": (True, 0, 6),  # 0 = Monday
}


def validate(data):
    """Return (clean_values, errors). errors maps field name -> message."""
    clean, errors = {}, {}
    for name, (whole, lo, hi) in RULES.items():
        if data.get(name) in (None, ""):
            errors[name] = "This field is required."
            continue
        try:
            value = float(data[name])
            if not math.isfinite(value):
                raise ValueError
        except (TypeError, ValueError):
            errors[name] = "Must be a valid number."
            continue
        if whole and value != int(value):
            errors[name] = "Must be a whole number."
        elif not lo <= value <= hi:
            errors[name] = f"Must be between {lo} and {hi}."
        else:
            clean[name] = int(value) if whole else value

    # Categorical fields: reject values the model has never seen
    # (OneHotEncoder would silently ignore them and give a misleading price).
    for name in ("city", "statezip"):
        value = str(data.get(name) or "").strip()
        if not value:
            errors[name] = "This field is required."
        elif value not in CATEGORIES.get(name, []):
            errors[name] = f"'{value}' was not in the training data. Use /api/options."
        else:
            clean[name] = value

    # Cross-field checks (only if the individual fields were fine)
    if not errors:
        if clean["yr_renovated"] and clean["yr_renovated"] < clean["yr_built"]:
            errors["yr_renovated"] = "Renovation year cannot be before the year built."
        if clean["Day"] > calendar.monthrange(2014, clean["Month"])[1]:
            errors["Day"] = "This day does not exist in the selected month."
        if ZIPS_BY_CITY and clean["statezip"] not in ZIPS_BY_CITY.get(clean["city"], []):
            errors["statezip"] = f"{clean['statezip']} is not a ZIP code of {clean['city']}."
    return clean, errors


def fail(message, status, details=None):
    body = {"success": False, "error": message}
    if details:
        body["details"] = details
    return jsonify(body), status


# ---------------------------------- Routes ----------------------------------
@app.get("/api/health")
def health():
    ok = pipeline is not None
    return jsonify({"status": "ok" if ok else "error", "model_loaded": ok,
                    "features": FEATURES}), (200 if ok else 503)


@app.get("/api/options")
def options():
    if pipeline is None:
        return fail("Model is not loaded.", 503)
    return jsonify({"cities": sorted(CATEGORIES["city"]),
                    "statezips": sorted(CATEGORIES["statezip"]),
                    "zips_by_city": ZIPS_BY_CITY})  # null if options.json is absent


@app.post("/api/predict")
def predict():
    if pipeline is None:
        return fail("Model is not loaded.", 503)
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return fail("Request body must be a JSON object.", 400)

    clean, errors = validate(data)
    if errors:
        return fail("Invalid input.", 422, errors)

    # The model was trained with sqft_living = sqft_above + sqft_basement.
    if "sqft_living" in FEATURES:
        clean["sqft_living"] = clean["sqft_above"] + clean["sqft_basement"]

    row = pd.DataFrame([clean], columns=FEATURES)  # exact training column order
    price = float(pipeline.predict(row)[0])
    if price <= 0:
        return fail("These inputs fall outside the range the model can price reliably.", 422)
    return jsonify({"success": True, "predicted_price": round(price), "currency": "USD"})


# --------------------------- Error handlers (no crashes) ---------------------------
@app.errorhandler(404)
def not_found(_):
    return fail("Endpoint not found.", 404)


@app.errorhandler(405)
def bad_method(_):
    return fail("Method not allowed.", 405)


@app.errorhandler(Exception)
def unexpected(err):
    logging.exception("Unhandled error")
    return fail("Internal server error.", 500)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
