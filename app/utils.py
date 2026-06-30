from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf

from .config import FEATURE_COLUMNS
from .exceptions import DataFetchError


def normalize_ticker(ticker: str) -> str:
    ticker = ticker.strip().upper()
    if not ticker:
        raise DataFetchError("Ticker symbol is required.")
    return ticker


def fetch_stock_data(ticker: str, start: str, end: str | None = None) -> pd.DataFrame:
    ticker = normalize_ticker(ticker)
    df = yf.download(
        ticker,
        start=start,
        end=end,
        multi_level_index=False,
        progress=False,
    )

    if df.empty:
        raise DataFetchError(f"No stock data found for {ticker}.")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    required = {"Close", "Open", "Volume"}
    if not required.issubset(set(df.columns)):
        raise DataFetchError(f"Downloaded data for {ticker} is missing required columns.")

    return add_technical_indicators(df)


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["SMA_20"] = df["Close"].rolling(window=20).mean()

    change = df["Close"].diff()
    gain = change.mask(change < 0, 0)
    loss = -change.mask(change > 0, 0)
    avg_gain = gain.ewm(com=13, adjust=False).mean()
    avg_loss = loss.ewm(com=13, adjust=False).mean()
    rs = avg_gain / avg_loss
    df["RSI_14"] = 100 - (100 / (1 + rs))

    df.dropna(inplace=True)
    if df.empty:
        raise DataFetchError("Not enough rows to calculate SMA and RSI features.")

    return df


def frame_to_features(df: pd.DataFrame) -> np.ndarray:
    return df[FEATURE_COLUMNS].to_numpy()


def create_sequences(scaled_data: np.ndarray, window_size: int) -> tuple[np.ndarray, np.ndarray]:
    x, y = [], []
    for i in range(window_size, len(scaled_data)):
        x.append(scaled_data[i - window_size : i, :])
        y.append(scaled_data[i, 0])
    return np.array(x), np.array(y)


def inverse_close_prices(scaler, predicted_scaled: np.ndarray) -> np.ndarray:
    repeated = np.repeat(predicted_scaled, len(FEATURE_COLUMNS), axis=-1)
    return scaler.inverse_transform(repeated)[:, 0]

