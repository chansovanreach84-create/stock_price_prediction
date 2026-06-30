from __future__ import annotations

from keras.layers import GRU, Dense, Dropout, Input
from keras.models import Sequential
from keras.optimizers import Adam

from .config import FEATURE_COLUMNS


def build_gru_model(window_size: int) -> Sequential:
    model = Sequential(
        [
            Input(shape=(window_size, len(FEATURE_COLUMNS))),
            GRU(units=64, return_sequences=True),
            Dropout(0.2),
            GRU(units=32),
            Dropout(0.2),
            Dense(1),
        ]
    )
    model.compile(optimizer=Adam(learning_rate=0.0001), loss="mse")
    return model

