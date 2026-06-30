from __future__ import annotations

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import DEFAULT_START, DEFAULT_TICKER, FRONTEND_DIR
from .pipeline import run_prediction_pipeline

app = FastAPI(
    title="GRU Stock Price Prediction API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount(
    "/static",
    StaticFiles(directory=FRONTEND_DIR),
    name="static"
)

@app.get("/")
def index():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/predict")
def predict(
    ticker: str = Query(DEFAULT_TICKER),
    start: str = Query(DEFAULT_START),
):
    return run_prediction_pipeline(
        ticker=ticker,
        start=start
    )
print("BASE_DIR =", FRONTEND_DIR)
print("Exists =", FRONTEND_DIR.exists())
print("Files =", list(FRONTEND_DIR.iterdir()))