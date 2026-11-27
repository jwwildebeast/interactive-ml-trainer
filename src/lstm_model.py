"""LSTM training wrapper, parameterized by a user-chosen architecture.

Kept free of any Streamlit import so it can be unit tested directly; the
page passes in its own Keras callbacks for live progress reporting.
"""

from dataclasses import dataclass, field

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

from src.sequences import PreparedSequences
from src.metrics import summary_metrics, confusion_matrix_df, classification_report_df


@dataclass
class LSTMConfig:
    layer_units: list[int] = field(default_factory=lambda: [64])
    dropout: float = 0.2
    dense_units: int = 32
    optimizer: str = "adam"
    learning_rate: float = 1e-3
    epochs: int = 20
    batch_size: int = 32
    validation_split: float = 0.15
    random_state: int = 0


@dataclass
class LSTMResult:
    model: keras.Model
    history: dict
    y_pred: np.ndarray
    y_proba: np.ndarray
    metrics: dict
    confusion_matrix: "object"
    classification_report: "object"


def build_lstm(num_timesteps: int, num_features: int, num_classes: int, config: LSTMConfig) -> keras.Model:
    model = keras.Sequential(name="lstm_fault_classifier")
    model.add(layers.Input(shape=(num_timesteps, num_features)))

    for i, units in enumerate(config.layer_units):
        return_sequences = i < len(config.layer_units) - 1
        model.add(layers.LSTM(units, return_sequences=return_sequences))
        if config.dropout > 0:
            model.add(layers.Dropout(config.dropout))

    if config.dense_units > 0:
        model.add(layers.Dense(config.dense_units, activation="relu"))

    model.add(layers.Dense(num_classes, activation="softmax"))

    optimizer_cls = {"adam": keras.optimizers.Adam, "rmsprop": keras.optimizers.RMSprop}[config.optimizer]
    model.compile(
        optimizer=optimizer_cls(learning_rate=config.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_lstm(
    data: PreparedSequences,
    config: LSTMConfig,
    extra_callbacks: list | None = None,
) -> LSTMResult:
    keras.utils.set_random_seed(config.random_state)

    model = build_lstm(data.timesteps, data.num_features, data.num_classes, config)

    history = model.fit(
        data.x_train_scaled,
        data.y_train,
        epochs=config.epochs,
        batch_size=config.batch_size,
        validation_split=config.validation_split,
        callbacks=extra_callbacks or [],
        verbose=0,
    )

    y_proba = model.predict(data.x_test_scaled, verbose=0)
    y_pred = np.argmax(y_proba, axis=1)

    return LSTMResult(
        model=model,
        history=history.history,
        y_pred=y_pred,
        y_proba=y_proba,
        metrics=summary_metrics(data.y_test, y_pred),
        confusion_matrix=confusion_matrix_df(data.y_test, y_pred, data.class_labels),
        classification_report=classification_report_df(data.y_test, y_pred, data.class_labels),
    )
