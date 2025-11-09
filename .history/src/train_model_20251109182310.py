# src/train_model.py
import argparse, json, hashlib
from pathlib import Path
import math
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

FEATURES = ["budget_millionusd", "votes_count", "duration_min"]
TARGET = "imdb_score"

def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return {"MAE": round(mae, 3), "RMSE": round(rmse, 3), "R2": round(r2, 3)}

def train_all(df: pd.DataFrame):
    X, y = df[FEATURES], df[TARGET]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(Xtr)
    Xte_s = scaler.transform(Xte)

    results = []

    # Linear (multiple) regression
    lin = LinearRegression()
    lin.fit(Xtr_s, ytr)
    res_lin = evaluate(yte, lin.predict(Xte_s))
    results.append({"Model": "Linear Regression", **res_lin})

    # Ridge (CV)
    ridge_gs = GridSearchCV(Ridge(), {"alpha": [0.001, 0.01, 0.1, 1, 5, 10, 50, 100]}, cv=5, scoring="r2")
    ridge_gs.fit(Xtr_s, ytr)
    ridge = Ridge(alpha=ridge_gs.best_params_["alpha"])
    ridge.fit(Xtr_s, ytr)
    res_ridge = evaluate(yte, ridge.predict(Xte_s))
    results.append({"Model": f"Ridge Regression (α={ridge_gs.best_params_['alpha']})", **res_ridge})

    # Lasso (CV)
    lasso_gs = GridSearchCV(Lasso(), {"alpha": [0.0001, 0.001, 0.01, 0.1, 0.5, 1, 5, 10]}, cv=5, scoring="r2")
    lasso_gs.fit(Xtr_s, ytr)
    lasso = Lasso(alpha=lasso_gs.best_params_["alpha"])
    lasso.fit(Xtr_s, ytr)
    res_lasso = evaluate(yte, lasso.predict(Xte_s))
    results.append({"Model": f"Lasso Regression (α={lasso_gs.best_params_['alpha']})", **res_lasso})

    # choose best by R2
    df_res = pd.DataFrame(results).sort_values("R2", ascending=False).reset_index(drop=True)
    best_name = df_res.iloc[0]["Model"]
    best = lin if best_name == "Linear Regression" else ridge if "Ridge" in best_name else lasso

    return df_res, best, scaler, best_name

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", default="artifacts/clean.parquet")
    ap.add_argument("--models_dir", default="models")
    ap.add_argument("--metrics_csv", default="artifacts/model_comparison.csv")
    ap.add_argument("--version", default="1.0.0")
    args = ap.parse_args()

    Path(args.models_dir).mkdir(parents=True, exist_ok=True)
    Path("artifacts").mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.clean)
    df_res, best_model, scaler, best_name = train_all(df)

    # save metrics
    df_res.to_csv(args.metrics_csv, index=False)

    # save artifacts
    model_path = Path(args.models_dir) / "movie_rating_model.joblib"
    scaler_path = Path(args.models_dir) / "movie_scaler.joblib"
    joblib.dump(best_model, model_path)
    joblib.dump(scaler, scaler_path)

    # manifest
    sha = hashlib.sha256(open(model_path, "rb").read()).hexdigest()
    manifest = {
        "project": "movie-rating-predictor",
        "version": args.version,
        "model_name": best_name,
        "features": FEATURES,
        "target": TARGET,
        "artifact": str(model_path),
        "scaler": str(scaler_path),
        "sha256": sha
    }
    with open(Path(args.models_dir) / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print(" Training done. Saved:")
    print("   -", model_path)
    print("   -", scaler_path)
    print("   - models/manifest.json")
    print("\n Metrics:\n", df_res)
