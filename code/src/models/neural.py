from __future__ import annotations

import os

import numpy as np
import pandas as pd

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import tensorflow as tf
from tensorflow.keras import Model, layers

from src.models.base import BaseResearchModel

try:
    tf.config.set_visible_devices([], "GPU")
except Exception:
    pass


class KerasSequenceModel(BaseResearchModel):
    task_kind = "regression"

    def __init__(self, config: dict):
        super().__init__(config)
        self.model: Model | None = None
        self.lag_columns: list[str] = []
        self.extra_columns: list[str] = []

    def _build_model(self, window: int, extra_dim: int) -> Model:
        raise NotImplementedError

    def _split_inputs(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray | None]:
        lag_columns = sorted(
            [column for column in X.columns if "_lag_" in column],
            key=lambda name: int(name.rsplit("_", 1)[-1]),
        )
        if not lag_columns:
            raise ValueError("Neural sequence models require lag features.")
        self.lag_columns = lag_columns
        values = X[lag_columns].fillna(0.0).to_numpy(dtype="float32")
        sequence = values.reshape(values.shape[0], values.shape[1], 1)

        extra_columns = [column for column in X.columns if column not in lag_columns and X[column].dtype != "object"]
        self.extra_columns = extra_columns
        if not extra_columns:
            return sequence, None

        extra = X[extra_columns].fillna(0.0).to_numpy(dtype="float32")
        return sequence, extra

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "KerasSequenceModel":
        X_seq, X_extra = self._split_inputs(X)
        y_values = y.to_numpy(dtype="float32")
        self.model = self._build_model(X_seq.shape[1], 0 if X_extra is None else X_extra.shape[1])
        inputs = X_seq if X_extra is None else [X_seq, X_extra]
        self.model.fit(
            inputs,
            y_values,
            epochs=int(self.config.get("epochs", 30)),
            batch_size=int(self.config.get("batch_size", 32)),
            verbose=0,
        )
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        if self.model is None:
            raise RuntimeError("Model must be fitted before prediction.")
        X_seq = X[self.lag_columns].fillna(0.0).to_numpy(dtype="float32").reshape(len(X), len(self.lag_columns), 1)
        inputs: np.ndarray | list[np.ndarray]
        if self.extra_columns:
            X_extra = X[self.extra_columns].fillna(0.0).to_numpy(dtype="float32")
            inputs = [X_seq, X_extra]
        else:
            inputs = X_seq
        values = self.model.predict(inputs, verbose=0).reshape(-1)
        return pd.Series(values, index=X.index)


class LSTMForecastModel(KerasSequenceModel):
    def _build_model(self, window: int, extra_dim: int) -> Model:
        seq_inp = layers.Input(shape=(window, 1), name="sequence")
        x = layers.LSTM(int(self.config.get("units", 32)), dropout=float(self.config.get("dropout", 0.1)))(seq_inp)
        inputs: list[tf.Tensor] = [seq_inp]
        if extra_dim > 0:
            extra_inp = layers.Input(shape=(extra_dim,), name="extra_features")
            extra_branch = layers.Dense(int(self.config.get("dense_units", 16)), activation="relu")(extra_inp)
            x = layers.Concatenate()([x, extra_branch])
            inputs.append(extra_inp)
        out = layers.Dense(1)(x)
        model = Model(inputs, out)
        model.compile(optimizer="adam", loss="mse")
        return model


class TransformerForecastModel(KerasSequenceModel):
    def _build_model(self, window: int, extra_dim: int) -> Model:
        hidden = int(self.config.get("hidden_dim", 32))
        seq_inp = layers.Input(shape=(window, 1), name="sequence")
        x = layers.Dense(hidden)(seq_inp)
        attention = layers.MultiHeadAttention(num_heads=2, key_dim=max(hidden // 2, 8))(x, x)
        x = layers.LayerNormalization()(x + attention)
        x = layers.GlobalAveragePooling1D()(x)
        inputs: list[tf.Tensor] = [seq_inp]
        if extra_dim > 0:
            extra_inp = layers.Input(shape=(extra_dim,), name="extra_features")
            extra_branch = layers.Dense(hidden, activation="relu")(extra_inp)
            x = layers.Concatenate()([x, extra_branch])
            inputs.append(extra_inp)
        x = layers.Dense(hidden, activation="relu")(x)
        out = layers.Dense(1)(x)
        model = Model(inputs, out)
        model.compile(optimizer="adam", loss="mse")
        return model


class DLinearForecastModel(KerasSequenceModel):
    def _build_model(self, window: int, extra_dim: int) -> Model:
        seq_inp = layers.Input(shape=(window, 1), name="sequence")
        kernel_size = int(self.config.get("moving_avg_window", min(5, window)))
        trend = layers.AveragePooling1D(pool_size=kernel_size, strides=1, padding="same")(seq_inp)
        seasonal = layers.Subtract()([seq_inp, trend])

        trend_flat = layers.Flatten()(trend)
        seasonal_flat = layers.Flatten()(seasonal)

        trend_out = layers.Dense(1, use_bias=False, name="trend_linear")(trend_flat)
        seasonal_out = layers.Dense(1, use_bias=False, name="seasonal_linear")(seasonal_flat)
        x = layers.Add()([trend_out, seasonal_out])

        inputs: list[tf.Tensor] = [seq_inp]
        if extra_dim > 0:
            extra_inp = layers.Input(shape=(extra_dim,), name="extra_features")
            extra_branch = layers.Dense(int(self.config.get("dense_units", 16)), activation="relu")(extra_inp)
            x = layers.Concatenate()([x, extra_branch])
            x = layers.Dense(1)(x)
            inputs.append(extra_inp)

        model = Model(inputs, x)
        model.compile(optimizer="adam", loss="mse")
        return model


class TiDEForecastModel(KerasSequenceModel):
    def _build_model(self, window: int, extra_dim: int) -> Model:
        hidden = int(self.config.get("hidden_dim", 64))
        dropout = float(self.config.get("dropout", 0.1))

        seq_inp = layers.Input(shape=(window, 1), name="sequence")
        seq_flat = layers.Flatten()(seq_inp)

        inputs: list[tf.Tensor] = [seq_inp]
        branches: list[tf.Tensor] = [seq_flat]

        if extra_dim > 0:
            extra_inp = layers.Input(shape=(extra_dim,), name="extra_features")
            extra_branch = layers.LayerNormalization()(extra_inp)
            branches.append(extra_branch)
            inputs.append(extra_inp)

        x = branches[0] if len(branches) == 1 else layers.Concatenate()(branches)
        skip = layers.Dense(1, name="linear_skip")(x)

        x = layers.Dense(hidden, activation="relu")(x)
        x = layers.Dropout(dropout)(x)
        x = layers.Dense(hidden, activation="relu")(x)
        x = layers.Dropout(dropout)(x)
        x = layers.Dense(max(hidden // 2, 16), activation="relu")(x)
        x = layers.Dense(1)(x)
        out = layers.Add()([x, skip])

        model = Model(inputs, out)
        model.compile(optimizer="adam", loss="mse")
        return model
