# app stub
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import joblib, pandas as pd, json, os

APP_DIR = os.path.dirname(__file__)
MODELS_DIR = os.path.abspath(os.path.join(APP_DIR, "..", "models"))
TEMPLATES_DIR = os.path.join(APP_DIR, "templates")
STATIC_DIR = os.path.join(APP_DIR, "static")

app = FastAPI(title=" Movie Rating Predictor")

# static & templates
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
templates = Jinja2Templates(directory=TEMPLATES_DIR)

# load artifacts
with open(os.path.join(MODELS_DIR, "manifest.json")) as f:
    manifest = json.load(f)
model  = joblib.load(os.path.join(MODELS_DIR, "movie_rating_model.joblib"))
scaler = joblib.load(os.path.join(MODELS_DIR, "movie_scaler.joblib"))

# -------- APIs --------
@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/ready")
def ready():
    return {"model": manifest["model_name"], "version": manifest["version"]}

@app.post("/predict", response_class=JSONResponse)
def predict(payload: dict):
    X = pd.DataFrame([{
        "budget_millionusd": float(payload.get("budget_millionusd", 0.0)),
        "votes_count":       float(payload.get("votes_count", 0.0)),
        "duration_min":      float(payload.get("duration_min", 0.0)),
    }])
    Xs = scaler.transform(X)
    yhat = float(model.predict(Xs)[0])
    return {"imdb_score_pred": yhat, "model": manifest["model_name"]}

# -------- UI --------
@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "model_name": manifest["model_name"],
            "version": manifest["version"],
        },
    )

@app.post("/predict-ui", response_class=HTMLResponse)
async def predict_ui(
    request: Request,
    budget_millionusd: float = Form(...),
    votes_count: float = Form(...),
    duration_min: float = Form(...),
):
    X = pd.DataFrame([{
        "budget_millionusd": budget_millionusd,
        "votes_count": votes_count,
        "duration_min": duration_min,
    }])
    Xs = scaler.transform(X)
    yhat = float(model.predict(Xs)[0])

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "model_name": manifest["model_name"],
            "version": manifest["version"],
            "prediction": round(yhat, 3),
            "form_values": {
                "budget_millionusd": budget_millionusd,
                "votes_count": votes_count,
                "duration_min": duration_min,
            }
        },
    )
