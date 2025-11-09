# src/evaluate_model.py
import json, joblib
from pathlib import Path
import pandas as pd

def smoke_predict() -> float:
    manifest = json.load(open("models/manifest.json"))
    model = joblib.load(manifest["artifact"])
    scaler = joblib.load(manifest["scaler"])
    X = pd.DataFrame([{
        "budget_millionusd": 50.0,
        "votes_count": 2_000_000.0,
        "duration_min": 110.0
    }])
    Xs = scaler.transform(X)
    yhat = float(model.predict(Xs)[0])
    return yhat

if __name__ == "__main__":
    # Ensure artifacts exist
    for p in ["models/movie_rating_model.joblib", "models/movie_scaler.joblib", "models/manifest.json"]:
        assert Path(p).exists(), f"Missing artifact: {p}"
    y = smoke_predict()
    print(f" Smoke prediction OK. ŷ = {round(y,3)}")
