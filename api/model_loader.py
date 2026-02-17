import joblib
import json
import glob

MODEL_DIR = "models"

def get_latest_model():
    models = sorted(glob.glob(f"{MODEL_DIR}/*.joblib"))
    if not models:
        raise RuntimeError("No model artifacts found")
    return models[-1]

def get_latest_metadata():
    metas = sorted(glob.glob(f"{MODEL_DIR}/*_meta.json"))
    if not metas:
        raise RuntimeError("No metadata files found")
    return metas[-1]

def load_model():
    return joblib.load(get_latest_model())

def load_metadata():
    with open(get_latest_metadata()) as f:
        return json.load(f)
