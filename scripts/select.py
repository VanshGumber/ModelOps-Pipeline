import os
import json
from datetime import datetime
import joblib
from scripts.topsis import topsis


def select_best(results_df, trained_models, weights, impacts, config, model_dir="models"):

    ranked = topsis(results_df, weights, impacts)

    best_model_name = ranked.sort_values("Rank").iloc[0]["Model"]
    best_model = trained_models[best_model_name]

    os.makedirs(model_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    model_tag = f"model_{timestamp}"

    model_path = os.path.join(model_dir, f"{model_tag}.joblib")
    meta_path = os.path.join(model_dir, f"{model_tag}_meta.json")

    joblib.dump(best_model, model_path)

    metadata = {
        "model_name": best_model_name,
        "timestamp": timestamp,
        "metrics": ranked.iloc[0].to_dict(),
        "config": config
    }

    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=4)

    print(f"Saved model → {model_path}")
    print(f"Saved metadata → {meta_path}")

    return ranked, best_model_name
