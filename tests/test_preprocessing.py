import pandas as pd
import pytest

from src.preprocessing import (
    detect_datetime_columns,
    detect_numeric_columns,
    guess_target_column,
    prepare_dataset,
)


def test_detect_datetime_columns(synthetic_df):
    assert detect_datetime_columns(synthetic_df) == ["timestamp"]


def test_detect_numeric_columns_excludes_target(synthetic_df):
    numeric = detect_numeric_columns(synthetic_df, exclude=["status"])
    assert set(numeric) == {"feature_1", "feature_2"}


def test_guess_target_column_prefers_status(synthetic_df):
    assert guess_target_column(synthetic_df) == "status"


def test_prepare_dataset_splits_and_scales(synthetic_df):
    prepared = prepare_dataset(
        synthetic_df, target_col="status", feature_cols=["feature_1", "feature_2"],
        datetime_col="timestamp", test_size=0.25, random_state=0,
    )
    assert prepared.num_classes == 2
    assert prepared.num_features == 2
    assert len(prepared.x_train) + len(prepared.x_test) == len(synthetic_df)
    # scaled train features should be roughly standardized
    assert abs(prepared.x_train_scaled.mean()) < 0.5


def test_prepare_dataset_missing_target_raises(synthetic_df):
    with pytest.raises(ValueError):
        prepare_dataset(synthetic_df, target_col="nope", feature_cols=["feature_1"])


def test_prepare_dataset_missing_feature_raises(synthetic_df):
    with pytest.raises(ValueError):
        prepare_dataset(synthetic_df, target_col="status", feature_cols=["nope"])


def test_prepare_dataset_requires_feature_columns(synthetic_df):
    with pytest.raises(ValueError):
        prepare_dataset(synthetic_df, target_col="status", feature_cols=[])


def test_detect_numeric_columns_excludes_all_nan_column():
    df = pd.DataFrame({
        "f1": [1.0, 2.0, 3.0],
        "empty_col": [None, None, None],
        "status": ["a", "b", "a"],
    })
    numeric = detect_numeric_columns(df, exclude=["status"])
    assert numeric == ["f1"]


def test_prepare_dataset_raises_clear_error_when_all_rows_dropped():
    df = pd.DataFrame({
        "f1": [1.0, 2.0, 3.0],
        "empty_col": [None, None, None],
        "status": ["a", "b", "a"],
    })
    with pytest.raises(ValueError, match="empty_col"):
        prepare_dataset(df, target_col="status", feature_cols=["f1", "empty_col"])


def test_prepare_dataset_drops_na_rows():
    df = pd.DataFrame({
        "f1": [1.0, 2.0, None, 4.0],
        "status": ["a", "a", "b", "b"],
    })
    prepared = prepare_dataset(df, target_col="status", feature_cols=["f1"], test_size=0.5)
    assert len(prepared.x_train) + len(prepared.x_test) == 3
