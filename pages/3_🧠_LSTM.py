"""LSTM page: configure sequence length + architecture, train live with progress."""

import streamlit as st

st.set_page_config(page_title="LSTM", page_icon="🧠", layout="wide")

from tensorflow import keras

from src.sequences import prepare_sequences
from src.lstm_model import LSTMConfig, train_lstm
from src.plotting import confusion_matrix_heatmap, roc_curve_chart, training_curve_chart, model_comparison_chart
from src.metrics import roc_curves
from src.palette import get_palette
from src.theme import is_dark_mode

pal = get_palette(dark=is_dark_mode())

st.title("🧠 LSTM")

df = st.session_state.get("df_raw")
column_choices = st.session_state.get("column_choices")
if df is None or column_choices is None:
    st.warning("Prepare your data on the **Home** page first.")
    st.stop()

st.markdown(
    "The LSTM reads short **sequences** of consecutive rows (sorted chronologically) "
    "rather than one row at a time, so it can learn how a condition develops over time. "
    "Sequences never cross from one labeled run into another."
)

with st.sidebar:
    st.header("Sequence")
    timesteps = st.slider("Sequence length (timesteps)", 1, 50, 10)

    st.header("Architecture")
    num_layers = st.slider("LSTM layers", 1, 3, 1)
    layer_units = [
        st.slider(f"Units in LSTM layer {i + 1}", 8, 128, 64, step=8)
        for i in range(num_layers)
    ]
    dropout = st.slider("Dropout", 0.0, 0.5, 0.2, step=0.05)
    dense_units = st.slider("Dense layer units (0 to skip)", 0, 128, 32, step=8)

    st.header("Training")
    optimizer = st.selectbox("Optimizer", ["adam", "rmsprop"])
    learning_rate = st.select_slider("Learning rate", [0.0001, 0.0003, 0.001, 0.003, 0.01], value=0.001)
    epochs = st.slider("Epochs", 1, 100, 20)
    batch_size = st.select_slider("Batch size", [8, 16, 32, 64, 128], value=32)
    validation_split = st.slider("Validation split", 0.05, 0.3, 0.15, step=0.05)
    random_state = st.number_input("Random seed", min_value=0, max_value=10_000, value=0)

if st.button("Train LSTM", type="primary"):
    try:
        prepared_seq = prepare_sequences(
            df,
            target_col=column_choices["target_col"],
            feature_cols=column_choices["feature_cols"],
            datetime_col=column_choices["datetime_col"],
            timesteps=timesteps,
            test_size=column_choices["test_size"],
            random_state=column_choices["random_state"],
        )
    except ValueError as e:
        st.error(str(e))
        st.stop()

    config = LSTMConfig(
        layer_units=layer_units,
        dropout=dropout,
        dense_units=dense_units,
        optimizer=optimizer,
        learning_rate=learning_rate,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        random_state=int(random_state),
    )

    progress_bar = st.progress(0.0, text="Starting training...")

    class _StProgress(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            frac = (epoch + 1) / config.epochs
            logs = logs or {}
            progress_bar.progress(
                frac,
                text=f"Epoch {epoch + 1}/{config.epochs} — loss {logs.get('loss', 0):.3f}, "
                     f"val_loss {logs.get('val_loss', 0):.3f}",
            )

    with st.spinner("Training..."):
        st.session_state.lstm_result = train_lstm(prepared_seq, config, extra_callbacks=[_StProgress()])
        st.session_state.lstm_prepared = prepared_seq
    progress_bar.progress(1.0, text="Done.")

result = st.session_state.get("lstm_result")
lstm_prepared = st.session_state.get("lstm_prepared")
if result is None:
    st.info("Configure the sequence length and architecture in the sidebar, then train.")
    st.stop()

st.subheader("Results")
metric_cols = st.columns(4)
for col, (name, value) in zip(metric_cols, result.metrics.items()):
    col.metric(name, f"{value:.3f}")

col_left, col_right = st.columns(2)
with col_left:
    st.plotly_chart(training_curve_chart(result.history["loss"], result.history["val_loss"], "Loss", pal), width="stretch")
with col_right:
    st.plotly_chart(training_curve_chart(result.history["accuracy"], result.history["val_accuracy"], "Accuracy", pal), width="stretch")

col_left2, col_right2 = st.columns(2)
with col_left2:
    st.plotly_chart(confusion_matrix_heatmap(result.confusion_matrix, pal), width="stretch")
with col_right2:
    curves = roc_curves(lstm_prepared.y_test, result.y_proba, lstm_prepared.num_classes)
    st.plotly_chart(roc_curve_chart(curves, lstm_prepared.class_labels, pal), width="stretch")

st.subheader("Classification report")
st.dataframe(result.classification_report.style.format("{:.3f}"), width="stretch")

rf_result = st.session_state.get("rf_result")
if rf_result is not None:
    st.subheader("vs. Random Forest")
    st.plotly_chart(
        model_comparison_chart({"Random Forest": rf_result.metrics, "LSTM": result.metrics}, pal),
        width="stretch",
    )
