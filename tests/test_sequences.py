import numpy as np
import pandas as pd
import pytest

from src.sequences import build_windows, prepare_sequences


def test_build_windows_respects_block_boundaries():
    df = pd.DataFrame({
        "f1": [1, 2, 3, 10, 11, 12, 13],
        "status": ["a", "a", "a", "b", "b", "b", "b"],
    })
    windows, labels = build_windows(df, ["f1"], "status", timesteps=2)
    # block 'a' (3 rows) -> 2 windows, block 'b' (4 rows) -> 3 windows
    assert len(windows) == 5
    assert windows.shape == (5, 2, 1)
    assert list(labels).count("a") == 2
    assert list(labels).count("b") == 3
    # no window mixes both labels' values (a block stays < 10, b block >= 10)
    for w in windows:
        assert (w < 10).all() or (w >= 10).all()


def test_build_windows_too_long_raises():
    df = pd.DataFrame({"f1": [1, 2], "status": ["a", "a"]})
    with pytest.raises(ValueError):
        build_windows(df, ["f1"], "status", timesteps=5)


def test_prepare_sequences_shapes(synthetic_df):
    prepared = prepare_sequences(
        synthetic_df, target_col="status", feature_cols=["feature_1", "feature_2"],
        datetime_col="timestamp", timesteps=3, test_size=0.3, random_state=0,
    )
    assert prepared.x_train_scaled.shape[1:] == (3, 2)
    assert prepared.x_test_scaled.shape[1:] == (3, 2)
    assert prepared.num_classes == 2


def test_prepare_sequences_invalid_timesteps(synthetic_df):
    with pytest.raises(ValueError):
        prepare_sequences(
            synthetic_df, target_col="status", feature_cols=["feature_1"], timesteps=0,
        )
