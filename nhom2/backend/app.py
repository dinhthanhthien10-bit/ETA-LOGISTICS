from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS


# =========================
# 1. LOAD MODEL .PKL
# =========================

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
MODEL_DIR = BASE_DIR / "model"
PKL_PATH = MODEL_DIR / "eta_prediction_pipeline.pkl"

print("Dang load model .pkl...")

if not PKL_PATH.exists():
    raise FileNotFoundError(f"Khong tim thay file model .pkl tai: {PKL_PATH}")

PIPELINE = joblib.load(PKL_PATH)

GLOBAL_MODEL = PIPELINE["global_model"]
CONTEXT_MODEL = PIPELINE["context_model"]
CLUSTER_MODELS = PIPELINE["cluster_models"]

FEATURE_COLUMNS = PIPELINE["feature_columns"]
CATEGORY_MAPS = PIPELINE["category_maps"]
NUMERIC_MEDIANS = PIPELINE["numeric_medians"]
BIRCH_SCALING = PIPELINE["birch_scaling"]
BIRCH_DATA = PIPELINE["birch_data"]

# Serving dung LightGBM + context_cluster theo artifact da export.
# BIRCH chi tao context_cluster de bo sung ngu canh van hanh, khong duoc hieu
# la bang chung chac chan rang phan cum luon lam model tot hon moi baseline.
CONTEXT_FEATURE_COLUMNS = FEATURE_COLUMNS + ["context_cluster"]

BIRCH_CENTROIDS = BIRCH_DATA["LS"] / BIRCH_DATA["N"][:, None]
BIRCH_MICRO_TO_MACRO = BIRCH_DATA["micro_to_macro"]

RAW_INPUT_COLUMNS = {
    "market_id",
    "order_protocol",
    "store_primary_category",
    "store_id",
    "total_items",
    "subtotal",
    "num_distinct_items",
    "min_item_price",
    "max_item_price",
    "total_onshift_partners",
    "total_busy_partners",
    "total_outstanding_orders",
    "estimated_order_place_duration",
    "estimated_store_to_consumer_driving_duration",
}

print("Load model .pkl thanh cong!")


# =========================
# 2. FLASK APP
# =========================

app = Flask(__name__)
CORS(app)


# =========================
# 3. HELPER FUNCTIONS
# =========================

def to_float(value):
    try:
        if value is None or value == "":
            return np.nan
        return float(value)
    except Exception:
        return np.nan


def normalize_category(value):
    if value is None or value == "":
        return "unknown"

    try:
        return str(float(value))
    except Exception:
        return str(value)


def safe_divide(a, b):
    if pd.isna(a) or pd.isna(b) or b == 0:
        return np.nan
    return a / b


def json_number(value, digits=4):
    if value is None or pd.isna(value):
        return None

    number = float(value)
    if digits is None:
        return number
    return round(number, digits)


def json_int(value):
    if value is None or pd.isna(value):
        return None
    return int(value)


def validate_request_data(data):
    errors = []
    warnings = []

    total_items = to_float(data.get("total_items"))
    num_distinct_items = to_float(data.get("num_distinct_items"))

    if (
        not pd.isna(total_items)
        and not pd.isna(num_distinct_items)
        and num_distinct_items > total_items
    ):
        errors.append(
            "num_distinct_items khong duoc lon hon total_items"
        )

    total_onshift_partners = to_float(data.get("total_onshift_partners"))
    total_busy_partners = to_float(data.get("total_busy_partners"))

    if (
        not pd.isna(total_onshift_partners)
        and not pd.isna(total_busy_partners)
        and total_busy_partners > total_onshift_partners
    ):
        warnings.append(
            "total_busy_partners lon hon total_onshift_partners; "
            "request duoc xem la trang thai qua tai"
        )

    return errors, warnings


# =========================
# 4. FEATURE ENGINEERING
# =========================

def build_features(data):
    row = {}

    # 1. Category features
    row["market_id"] = normalize_category(data.get("market_id", "unknown"))
    row["order_protocol"] = normalize_category(data.get("order_protocol", "unknown"))
    row["store_primary_category"] = str(data.get("store_primary_category", "unknown"))
    row["store_id"] = str(data.get("store_id", "unknown"))

    # 2. Numeric raw features tu frontend
    numeric_input_cols = [
        "total_items",
        "subtotal",
        "num_distinct_items",
        "min_item_price",
        "max_item_price",
        "total_onshift_partners",
        "total_busy_partners",
        "total_outstanding_orders",
        "estimated_order_place_duration",
        "estimated_store_to_consumer_driving_duration",
    ]

    for col in numeric_input_cols:
        row[col] = to_float(data.get(col, np.nan))

    # 3. Missing / negative flags
    error_cols = [
        "min_item_price",
        "max_item_price",
        "total_onshift_partners",
        "total_busy_partners",
        "total_outstanding_orders",
        "estimated_order_place_duration",
        "estimated_store_to_consumer_driving_duration",
    ]

    for col in error_cols:
        row[f"{col}_was_missing"] = int(pd.isna(row[col]))
        row[f"{col}_was_negative"] = int(not pd.isna(row[col]) and row[col] < 0)

        if not pd.isna(row[col]) and row[col] < 0:
            row[col] = np.nan

    # 4. Sua loi min/max price bi dao
    if not pd.isna(row["min_item_price"]) and not pd.isna(row["max_item_price"]):
        row["price_inconsistent"] = int(row["min_item_price"] > row["max_item_price"])

        if row["min_item_price"] > row["max_item_price"]:
            row["min_item_price"], row["max_item_price"] = (
                row["max_item_price"],
                row["min_item_price"],
            )
    else:
        row["price_inconsistent"] = 0

    # 5. Time features
    created_at = pd.to_datetime(data.get("created_at"), errors="coerce")

    if pd.isna(created_at):
        row["created_hour"] = NUMERIC_MEDIANS.get("created_hour", 0)
        row["created_dayofweek"] = NUMERIC_MEDIANS.get("created_dayofweek", 0)
        row["created_day"] = NUMERIC_MEDIANS.get("created_day", 1)
        row["created_month"] = NUMERIC_MEDIANS.get("created_month", 1)
    else:
        row["created_hour"] = int(created_at.hour)
        row["created_dayofweek"] = int(created_at.dayofweek)
        row["created_day"] = int(created_at.day)
        row["created_month"] = int(created_at.month)

    row["is_weekend"] = int(row["created_dayofweek"] >= 5)
    row["is_lunch_time"] = int(11 <= row["created_hour"] <= 13)
    row["is_dinner_time"] = int(17 <= row["created_hour"] <= 20)
    row["is_late_night"] = int(row["created_hour"] >= 22 or row["created_hour"] <= 5)

    # 6. Ratio / interaction features
    row["busy_ratio"] = safe_divide(
        row["total_busy_partners"],
        row["total_onshift_partners"],
    )

    if pd.isna(row["total_onshift_partners"]) or pd.isna(row["total_busy_partners"]):
        row["partner_supply_gap"] = np.nan
    else:
        row["partner_supply_gap"] = (
            row["total_onshift_partners"] - row["total_busy_partners"]
        )

    row["is_partner_overloaded"] = int(
        not pd.isna(row["total_busy_partners"])
        and not pd.isna(row["total_onshift_partners"])
        and row["total_busy_partners"] > row["total_onshift_partners"]
    )

    row["outstanding_per_onshift"] = safe_divide(
        row["total_outstanding_orders"],
        row["total_onshift_partners"],
    )

    row["outstanding_per_busy"] = safe_divide(
        row["total_outstanding_orders"],
        row["total_busy_partners"],
    )

    row["load_score"] = row["outstanding_per_onshift"]

    row["avg_item_price"] = safe_divide(
        row["subtotal"],
        row["total_items"],
    )

    row["avg_distinct_item_price"] = safe_divide(
        row["subtotal"],
        row["num_distinct_items"],
    )

    row["items_per_distinct"] = safe_divide(
        row["total_items"],
        row["num_distinct_items"],
    )

    if pd.isna(row["max_item_price"]) or pd.isna(row["min_item_price"]):
        row["item_price_range"] = np.nan
    else:
        row["item_price_range"] = row["max_item_price"] - row["min_item_price"]

    # 7. Log features
    row["log_subtotal"] = (
        np.log1p(row["subtotal"])
        if not pd.isna(row["subtotal"]) and row["subtotal"] >= 0
        else np.nan
    )

    row["log_total_items"] = (
        np.log1p(row["total_items"])
        if not pd.isna(row["total_items"]) and row["total_items"] >= 0
        else np.nan
    )

    row["log_num_distinct_items"] = (
        np.log1p(row["num_distinct_items"])
        if not pd.isna(row["num_distinct_items"]) and row["num_distinct_items"] >= 0
        else np.nan
    )

    return pd.DataFrame([row])


# =========================
# 5. BIRCH CLUSTER PREDICT
# =========================

def predict_context_cluster(feature_df):
    scaled_vals = []

    for col in BIRCH_SCALING["birch_features"]:
        if col in feature_df.columns:
            val = feature_df[col].iloc[0]
        else:
            val = NUMERIC_MEDIANS.get(col, 0)

        if pd.isna(val):
            val = NUMERIC_MEDIANS.get(col, 0)

        median = BIRCH_SCALING["median"].get(col, 0)
        iqr = BIRCH_SCALING["iqr"].get(col, 1)

        if iqr == 0:
            iqr = 1

        scaled_val = (val - median) / iqr
        scaled_vals.append(scaled_val)

    scaled_vals = np.array(scaled_vals, dtype=float)

    distances = np.sqrt(((BIRCH_CENTROIDS - scaled_vals) ** 2).sum(axis=1))
    nearest_micro_cluster = int(np.argmin(distances))
    macro_cluster = int(BIRCH_MICRO_TO_MACRO[nearest_micro_cluster])

    return macro_cluster


# =========================
# 6. ALIGN FEATURES
# =========================

def align_features(df, feature_cols):
    df = df.copy()

    for col in feature_cols:
        if col not in df.columns:
            if col in CATEGORY_MAPS:
                df[col] = "unknown"
            else:
                df[col] = NUMERIC_MEDIANS.get(col, 0)

    df = df[feature_cols].copy()

    for col in df.columns:
        if col in CATEGORY_MAPS:
            df[col] = df[col].astype(str)

            df[col] = df[col].apply(
                lambda x: x if x in CATEGORY_MAPS[col] else "unknown"
            )

            df[col] = pd.Categorical(
                df[col],
                categories=CATEGORY_MAPS[col],
            )
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].fillna(NUMERIC_MEDIANS.get(col, 0))

    return df


def build_diagnostics(raw_features, cluster):
    row = raw_features.iloc[0]
    generated_features = [
        col for col in raw_features.columns
        if col not in RAW_INPUT_COLUMNS
    ]

    return {
        "model_used": "LightGBM Regressor + context_cluster",
        "context_cluster": int(cluster),
        "busy_ratio": json_number(row.get("busy_ratio")),
        "load_score": json_number(row.get("load_score")),
        "partner_supply_gap": json_number(row.get("partner_supply_gap")),
        "is_partner_overloaded": json_int(row.get("is_partner_overloaded")),
        "created_hour": json_int(row.get("created_hour")),
        "created_dayofweek": json_int(row.get("created_dayofweek")),
        "is_lunch_time": json_int(row.get("is_lunch_time")),
        "is_dinner_time": json_int(row.get("is_dinner_time")),
        "is_weekend": json_int(row.get("is_weekend")),
        "generated_features": generated_features,
        "aligned_feature_count": len(CONTEXT_FEATURE_COLUMNS),
    }


# =========================
# 7. ROUTES
# =========================

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "message": "Backend dang chay va da load model .pkl thanh cong",
    })


@app.route("/", methods=["GET"])
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/<path:filename>", methods=["GET"])
def frontend_file(filename):
    return send_from_directory(FRONTEND_DIR, filename)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        if not data:
            return jsonify({"error": "Missing JSON input"}), 400

        validation_errors, input_warnings = validate_request_data(data)

        if validation_errors:
            return jsonify({
                "error": "Invalid input",
                "details": validation_errors,
            }), 400

        raw_features = build_features(data)

        cluster = predict_context_cluster(raw_features)
        raw_features["context_cluster"] = cluster

        X = align_features(raw_features, CONTEXT_FEATURE_COLUMNS)

        eta_pred = float(CONTEXT_MODEL.predict(X)[0])
        diagnostics = build_diagnostics(raw_features, cluster)

        return jsonify({
            "predicted_eta_minutes": round(eta_pred, 2),
            "predicted_eta_rounded": int(round(eta_pred)),
            "context_cluster": int(cluster),
            "model_used": diagnostics["model_used"],
            "busy_ratio": diagnostics["busy_ratio"],
            "load_score": diagnostics["load_score"],
            "partner_supply_gap": diagnostics["partner_supply_gap"],
            "is_partner_overloaded": diagnostics["is_partner_overloaded"],
            "generated_features": diagnostics["generated_features"],
            "diagnostics": diagnostics,
            "input_warnings": input_warnings,
            "message": f"ETA du doan khoang {int(round(eta_pred))} phut",
        })

    except Exception as e:
        return jsonify({
            "error": str(e),
        }), 500


# =========================
# 8. RUN APP
# =========================

if __name__ == "__main__":
    app.run(debug=True, port=5000, use_reloader=False)
