import json
import joblib
from pathlib import Path

import numpy as np
import lightgbm as lgb


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"


def load_json(filename):
    path = MODEL_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file: {path}")

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_lgb_model(filename):
    path = MODEL_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file model: {path}")

    return lgb.Booster(model_file=str(path))


print("Đang đóng gói model sang file .pkl...")

# 1. Load các model LightGBM đã train
global_model = load_lgb_model("twostage_global_model.txt")
context_model = load_lgb_model("lightgbm_with_context_cluster_model.txt")

# 2. Load các file xử lý dữ liệu
feature_columns = load_json("twostage_feature_columns.json")
category_maps = load_json("twostage_category_maps.json")
numeric_medians = load_json("twostage_numeric_medians.json")
birch_scaling = load_json("birch_scaling.json")

# 3. Load BIRCH artifact
birch_path = MODEL_DIR / "simple_birch_artifacts.npz"
if not birch_path.exists():
    raise FileNotFoundError(f"Không tìm thấy file BIRCH: {birch_path}")

birch_artifact = np.load(birch_path)

birch_data = {}
for key in birch_artifact.files:
    birch_data[key] = birch_artifact[key]

# 4. Load các cluster model nếu có
cluster_models = {}

cluster_model_dir = MODEL_DIR / "cluster_models"

if cluster_model_dir.exists():
    for model_path in cluster_model_dir.glob("cluster_*.txt"):
        cluster_id = int(model_path.stem.replace("cluster_", ""))
        cluster_models[cluster_id] = lgb.Booster(model_file=str(model_path))

# 5. Đóng gói tất cả vào 1 object
eta_pipeline = {
    "project_name": "Context-Aware ETA Prediction",
    "model_type": "BIRCH + LightGBM",
    "global_model": global_model,
    "context_model": context_model,
    "cluster_models": cluster_models,
    "feature_columns": feature_columns,
    "category_maps": category_maps,
    "numeric_medians": numeric_medians,
    "birch_scaling": birch_scaling,
    "birch_data": birch_data,
}

# 6. Lưu ra file .pkl
output_path = MODEL_DIR / "eta_prediction_pipeline.pkl"
joblib.dump(eta_pipeline, output_path)

print("Đã lưu thành công:")
print(output_path)