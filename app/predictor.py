from __future__ import annotations

import json

import joblib
import numpy as np

from .config import DEFAULT_START, METADATA_PATH, MODEL_WEIGHTS_PATH, SCALER_PATH
from .exceptions import DataFetchError, ModelNotFoundError
from .model import build_gru_model
from .utils import fetch_stock_data, frame_to_features, inverse_close_prices, normalize_ticker


def load_prediction_assets():
    missing = [
        str(path.name)
        for path in [MODEL_WEIGHTS_PATH, SCALER_PATH, METADATA_PATH]
        if not path.exists()
    ]
    if missing:
        raise ModelNotFoundError(
            "Missing trained files: "
            + ", ".join(missing)
            + ". Run `python train.py --ticker AAPL` first."
        )

    with METADATA_PATH.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    window_size = int(metadata["window_size"])
    model = build_gru_model(window_size)
    model.load_weights(MODEL_WEIGHTS_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler, metadata


def predict_next_close(ticker: str, start: str = DEFAULT_START) -> dict:
    ticker = normalize_ticker(ticker)
    model, scaler, metadata = load_prediction_assets()
    window_size = int(metadata["window_size"])

    df = fetch_stock_data(ticker, start=start, end=None)
    if len(df) <= window_size:
        raise DataFetchError(f"Need more than {window_size} prepared rows for prediction.")

    feature_values = frame_to_features(df)
    scaled_values = scaler.transform(feature_values)
    latest_window = scaled_values[-window_size:].reshape(1, window_size, scaled_values.shape[1])

    predicted_scaled = model.predict(latest_window, verbose=0)
    predicted_close = float(inverse_close_prices(scaler, predicted_scaled)[0])
    current_close = float(df["Close"].iloc[-1])
    change = predicted_close - current_close
    change_percent = (change / current_close) * 100

    history = [
        {"date": str(index.date()), "close": round(float(row["Close"]), 2)}
        for index, row in df.tail(60).iterrows()
    ]

    return {
        "ticker": ticker,
        "window_size": window_size,
        "mape": metadata.get("mape"),
        "current_price": round(current_close, 2),
        "predicted_price": round(predicted_close, 2),
        "change": round(change, 2),
        "change_percent": round(change_percent, 2),
        "history": history,
    }

