from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
FRONTEND_DIR = BASE_DIR / "frontend"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_WEIGHTS_PATH = MODEL_DIR / "model_gru_weights.weights.h5"
SCALER_PATH = MODEL_DIR / "scaler.pkl"
METADATA_PATH = MODEL_DIR / "metadata.json"

DEFAULT_TICKER = "AAPL"
DEFAULT_START = "2000-01-01"
DEFAULT_END = "2026-01-01"
DEFAULT_WINDOW_SIZE = 90
WINDOW_SIZES = [30, 60, 90]
FEATURE_COLUMNS = ["Close", "Open", "Volume", "RSI_14", "SMA_20"]

