from __future__ import annotations

from .config import DEFAULT_START
from .predictor import predict_next_close


def run_prediction_pipeline(ticker: str, start: str = DEFAULT_START) -> dict:
    return predict_next_close(ticker=ticker, start=start)

