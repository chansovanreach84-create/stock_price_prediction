class StockPredictionError(Exception):
    """Base exception for project-specific prediction errors."""


class ModelNotFoundError(StockPredictionError):
    """Raised when the trained GRU weights, scaler, or metadata are missing."""


class DataFetchError(StockPredictionError):
    """Raised when market data cannot be downloaded or prepared."""

