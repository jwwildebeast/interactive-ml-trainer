from src.sequences import prepare_sequences
from src.lstm_model import LSTMConfig, train_lstm


def test_train_lstm_on_separable_data(synthetic_df):
    prepared = prepare_sequences(
        synthetic_df, target_col="status", feature_cols=["feature_1", "feature_2"],
        datetime_col="timestamp", timesteps=3, test_size=0.3, random_state=0,
    )
    config = LSTMConfig(layer_units=[8], dense_units=0, epochs=5, batch_size=8, validation_split=0.2)
    result = train_lstm(prepared, config)

    assert result.metrics["Accuracy"] >= 0.8
    assert "loss" in result.history and "val_loss" in result.history
    assert len(result.history["loss"]) == config.epochs
    assert result.y_proba.shape == (len(prepared.y_test), prepared.num_classes)
