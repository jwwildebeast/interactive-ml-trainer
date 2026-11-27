"""Sliding-window sequence construction for the LSTM, kept separate from the
flat row-wise prep the Random Forest uses.

Windows are built from chronologically-ordered rows and never cross a
boundary where the target label changes, so a sequence never blends two
different operating states together.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

from src.preprocessing import clean_and_order_df


def build_windows(
    clean_df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    timesteps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Slide a window of length `timesteps` over each contiguous label block.

    Each window's label is the label of its last row (the block's label,
    since all rows in a block share one label).
    """
    features = clean_df[feature_cols].to_numpy(dtype=float)
    labels = clean_df[target_col].to_numpy()

    block_id = (clean_df[target_col] != clean_df[target_col].shift()).cumsum().to_numpy()

    windows, window_labels = [], []
    for b in np.unique(block_id):
        idx = np.where(block_id == b)[0]
        block_features = features[idx]
        block_label = labels[idx[0]]
        if len(idx) < timesteps:
            continue
        for start in range(0, len(idx) - timesteps + 1):
            windows.append(block_features[start:start + timesteps])
            window_labels.append(block_label)

    if not windows:
        raise ValueError(
            f"No contiguous run of rows is at least {timesteps} rows long. "
            "Lower the sequence length."
        )
    return np.stack(windows), np.array(window_labels)


class PreparedSequences:
    def __init__(
        self,
        df: pd.DataFrame,
        target_col: str,
        feature_cols: list[str],
        datetime_col: str | None,
        timesteps: int = 1,
        test_size: float = 0.2,
        random_state: int = 0,
    ):
        clean = clean_and_order_df(df, target_col, feature_cols, datetime_col)
        windows, window_labels = build_windows(clean, feature_cols, target_col, timesteps)

        self.feature_cols = feature_cols
        self.target_col = target_col
        self.timesteps = timesteps

        self.label_encoder = LabelEncoder()
        y = self.label_encoder.fit_transform(window_labels.astype(str))
        self.class_labels = list(self.label_encoder.classes_)
        self.num_classes = len(self.class_labels)

        can_stratify = self.num_classes > 1 and np.min(np.bincount(y)) >= 2
        self.x_train, self.x_test, self.y_train, self.y_test = train_test_split(
            windows, y, test_size=test_size, random_state=random_state,
            shuffle=True, stratify=y if can_stratify else None,
        )

        # Fit the scaler on flattened training rows only, then reshape back.
        n_train, t, f = self.x_train.shape
        self.scaler = StandardScaler()
        self.x_train_scaled = self.scaler.fit_transform(
            self.x_train.reshape(-1, f)
        ).reshape(n_train, t, f)

        n_test = self.x_test.shape[0]
        self.x_test_scaled = self.scaler.transform(
            self.x_test.reshape(-1, f)
        ).reshape(n_test, t, f)

    @property
    def num_features(self) -> int:
        return len(self.feature_cols)


def prepare_sequences(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    datetime_col: str | None = None,
    timesteps: int = 1,
    test_size: float = 0.2,
    random_state: int = 0,
) -> PreparedSequences:
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Feature column(s) not found: {missing}")
    if timesteps < 1:
        raise ValueError("Sequence length must be at least 1.")

    return PreparedSequences(
        df, target_col, feature_cols, datetime_col, timesteps, test_size, random_state
    )
