"""Dataset-agnostic preprocessing: column detection, cleaning, encoding, splitting."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split


def detect_datetime_columns(df: pd.DataFrame) -> list[str]:
    """Columns that look like timestamps, by dtype or by name."""
    candidates = []
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            candidates.append(col)
            continue
        if "time" in col.lower() or "date" in col.lower():
            try:
                pd.to_datetime(df[col], errors="raise")
                candidates.append(col)
            except (ValueError, TypeError):
                pass
    return candidates


def detect_numeric_columns(df: pd.DataFrame, exclude: list[str]) -> list[str]:
    """Numeric columns, excluding `exclude` and any column that is entirely empty."""
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    return [c for c in numeric if c not in exclude and df[c].notna().any()]


def guess_target_column(df: pd.DataFrame) -> str | None:
    """Best-effort guess at a label column: non-numeric, low cardinality."""
    non_numeric = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if "status" in df.columns:
        return "status"
    for col in non_numeric:
        if 2 <= df[col].nunique() <= 50:
            return col
    return non_numeric[0] if non_numeric else None


def clean_and_order_df(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    datetime_col: str | None,
) -> pd.DataFrame:
    """Drop NA rows in the columns we use, then sort chronologically if possible."""
    used_cols = feature_cols + [target_col]
    clean = df[used_cols].dropna().reset_index(drop=True)
    if len(clean) == 0:
        na_counts = df[used_cols].isna().sum()
        affected = na_counts[na_counts > 0].sort_values(ascending=False)
        detail = ", ".join(f"'{col}' ({n} of {len(df)} rows missing)" for col, n in affected.items())
        raise ValueError(
            "No rows are left after dropping missing values from the selected "
            f"columns. Affected columns: {detail or 'none found'}. Deselect any "
            "column that is empty or mostly empty, or pick different feature columns."
        )
    if datetime_col and datetime_col in df.columns:
        order = df.loc[clean.index, datetime_col]
        clean = clean.assign(_order=order.values).sort_values("_order").drop(columns="_order")
        clean = clean.reset_index(drop=True)
    return clean


class PreparedDataset:
    """Holds everything downstream pages need, keyed by a fixed random_state."""

    def __init__(
        self,
        df: pd.DataFrame,
        target_col: str,
        feature_cols: list[str],
        datetime_col: str | None,
        test_size: float = 0.2,
        random_state: int = 0,
    ):
        clean = clean_and_order_df(df, target_col, feature_cols, datetime_col)

        self.feature_cols = feature_cols
        self.target_col = target_col
        self.datetime_col = datetime_col

        self.label_encoder = LabelEncoder()
        y = self.label_encoder.fit_transform(clean[target_col].astype(str))
        self.class_labels = list(self.label_encoder.classes_)
        self.num_classes = len(self.class_labels)

        X = clean[feature_cols].to_numpy(dtype=float)

        can_stratify = self.num_classes > 1 and np.min(np.bincount(y)) >= 2
        self.x_train, self.x_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state,
            shuffle=True, stratify=y if can_stratify else None,
        )

        self.scaler = StandardScaler()
        self.x_train_scaled = self.scaler.fit_transform(self.x_train)
        self.x_test_scaled = self.scaler.transform(self.x_test)

        self.clean_df = clean
        self.row_order = clean.index

    @property
    def num_features(self) -> int:
        return len(self.feature_cols)


def prepare_dataset(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    datetime_col: str | None = None,
    test_size: float = 0.2,
    random_state: int = 0,
) -> PreparedDataset:
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Feature column(s) not found: {missing}")
    if not feature_cols:
        raise ValueError("At least one feature column is required.")

    return PreparedDataset(df, target_col, feature_cols, datetime_col, test_size, random_state)
