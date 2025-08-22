import os
import json

import numpy as np
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import joblib

app = Flask(__name__)
CORS(app)

# Save paths relative to this file
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.joblib")
FEATURES_PATH = os.path.join(BASE_DIR, "features.json")

# Default schema
DEFAULT_FEATURES = {
    "numerical": ["rainfall_mm", "avg_temp_c", "soil_ph", "soil_moisture_pct", "ndvi", "area_hectares"],
    "categorical": ["crop_type", "region", "irrigation_type"],
    "date": ["sowing_date"],  # expanded then dropped
    "target": "yield_t_per_hectare"
}

def expand_date_features(df, date_cols):
    """Expand date columns into year/month/day-of-year and drop originals."""
    df = df.copy()
    for col in date_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
            df[f"{col}_year"] = df[col].dt.year
            df[f"{col}_month"] = df[col].dt.month
            df[f"{col}_doy"] = df[col].dt.dayofyear
            df.drop(columns=[col], inplace=True)
    return df

def build_pipeline(numerical, categorical):
    preproc = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)
        ],
        remainder="drop"
    )
    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        random_state=42,
        n_jobs=-1
    )
    return Pipeline(steps=[("preprocess", preproc), ("model", model)])

def load_model():
    """Load model + feature schema; handle missing/corrupted files gracefully."""
    if not (os.path.exists(MODEL_PATH) and os.path.exists(FEATURES_PATH)):
        return None, None
    try:
        pipe = joblib.load(MODEL_PATH)
        with open(FEATURES_PATH, "r", encoding="utf-8") as f:
            feats = json.load(f)
        return pipe, feats
    except Exception:
        try:
            if os.path.exists(MODEL_PATH):
                os.remove(MODEL_PATH)
        except Exception:
            pass
        try:
            if os.path.exists(FEATURES_PATH):
                os.remove(FEATURES_PATH)
        except Exception:
            pass
        return None, None

def save_model(pipe, features):
    joblib.dump(pipe, MODEL_PATH)
    with open(FEATURES_PATH, "w", encoding="utf-8") as f:
        json.dump(features, f, ensure_ascii=False, indent=2)

@app.route("/features", methods=["GET"])
def get_features():
    _, feats = load_model()
    return jsonify(feats if feats else DEFAULT_FEATURES)

@app.route("/train", methods=["POST"])
def train():
    feats_override = request.json.get("features") if request.is_json else None
    features = feats_override or DEFAULT_FEATURES

    if request.content_type and request.content_type.startswith("multipart/form-data"):
        if "file" not in request.files:
            return jsonify({"error": "No file uploaded under key 'file'"}), 400
        df = pd.read_csv(request.files["file"])
    else:
        if not request.is_json or "data" not in request.json:
            return jsonify({"error": "Provide JSON with 'data' (array of rows)."}), 400
        df = pd.DataFrame(request.json["data"])

    target = features["target"]
    if target not in df.columns:
        candidates = [c for c in df.columns if "yield" in c.lower()]
        if candidates:
            target = candidates[0]
        else:
            return jsonify({
                "error": f"Target column '{features['target']}' not found.",
                "available_columns": list(map(str, df.columns))
            }), 400

    df = expand_date_features(df, features.get("date", []))

    num = features["numerical"] + \
          [f"{c}_year" for c in features.get("date", [])] + \
          [f"{c}_month" for c in features.get("date", [])] + \
          [f"{c}_doy" for c in features.get("date", [])]
    num = [c for c in num if c in df.columns]
    cat = [c for c in features["categorical"] if c in df.columns]

    missing = [c for c in (num + cat + [target]) if c not in df.columns]
    if missing:
        return jsonify({"error": f"Missing columns in dataset: {missing}"}), 400

    X = df[num + cat]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipe = build_pipeline(num, cat)
    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_test)

    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))  # ✅ fixed
    r2 = float(r2_score(y_test, preds))

    save_model(pipe, {"numerical": num, "categorical": cat, "date": [], "target": target})

    return jsonify({
        "message": "Model trained and saved.",
        "metrics": {"rmse": rmse, "r2": r2},
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "used_features": {"numerical": num, "categorical": cat, "target": target}
    })

@app.route("/predict", methods=["POST"])
def predict():
    pipe, feats = load_model()
    if pipe is None:
        return jsonify({"error": "Model not trained yet. Train first via /train."}), 400

    if not request.is_json or "rows" not in request.json:
        return jsonify({"error": "Provide JSON with 'rows' (array of feature objects)."}), 400

    rows = pd.DataFrame(request.json["rows"])

    expected_num = feats["numerical"]
    expected_cat = feats["categorical"]

    for col in expected_num:
        if col in rows.columns:
            rows[col] = pd.to_numeric(rows[col], errors="coerce")

    for col in expected_num + expected_cat:
        if col not in rows.columns:
            rows[col] = np.nan

    rows = rows[expected_num + expected_cat].fillna(0)

    preds = pipe.predict(rows)
    return jsonify({"predictions": list(map(float, preds))})

@app.route("/metrics", methods=["GET"])
def metrics():
    pipe, feats = load_model()
    if pipe is None:
        return jsonify({"trained": False})
    model = pipe.named_steps["model"]
    return jsonify({
        "trained": True,
        "algorithm": type(model).__name__,
        "n_estimators": getattr(model, "n_estimators", None),
        "features": feats
    })

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
