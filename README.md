# Stock Price Prediction

Deep learning project for predicting Apple stock price with a GRU model.

The model uses these features:

- Close
- Open
- Volume
- RSI_14
- SMA_20

Training compares window sizes `30`, `60`, and `90`, then saves the best model by MAPE.

## Project Structure

```text
STOCK_PRICE_PREDICTION/
├── app/
│   ├── __init__.py
│   ├── config.py
│   ├── exceptions.py
│   ├── utils.py
│   ├── model.py
│   ├── predictor.py
│   ├── pipeline.py
│   └── main.py
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
├── models/
│   ├── model_gru_weights.weights.h5
│   ├── scaler.pkl
│   └── metadata.json
├── outputs/
│   └── gru_window_comparison.png
├── train.py
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
└── pyproject.toml
```

The files inside `models/` and `outputs/gru_window_comparison.png` are created after training.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train and Test

```bash
python train.py --ticker AAPL --start 2000-01-01 --end 2026-01-01 --epochs 50 --windows 30 60 90
```

This will:

- Download AAPL data from Yahoo Finance.
- Calculate `SMA_20` and `RSI_14`.
- Train GRU models for each window size.
- Print MAPE for each window.
- Save the best model weights to `models/model_gru_weights.weights.h5`.
- Save the scaler to `models/scaler.pkl`.
- Save model metadata to `models/metadata.json`.
- Save the comparison chart to `outputs/gru_window_comparison.png`.

## Run the Web App

```bash
uvicorn app.main:app --reload
```

Open:

```text
http://127.0.0.1:8000
```

## API Endpoint

```text
GET /predict?ticker=AAPL&start=2000-01-01
```

## Docker

Train the model first if you want Docker to include the trained files.

```bash
docker build -t stock-price-prediction .
docker run -p 8000:8000 stock-price-prediction
```

# stock_price_prediction
