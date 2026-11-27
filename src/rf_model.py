"""Random Forest training wrapper, parameterized by user-chosen hyperparameters."""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from src.preprocessing import PreparedDataset
from src.metrics import summary_metrics, confusion_matrix_df, classification_report_df


@dataclass
class RFConfig:
    n_estimators: int = 200
    max_depth: int | None = None
    min_samples_split: int = 2
    min_samples_leaf: int = 1
    max_features: str = "sqrt"
    criterion: str = "gini"
    class_weight: str | None = None
    random_state: int = 0


@dataclass
class RFResult:
    model: RandomForestClassifier
    y_pred: np.ndarray
    y_proba: np.ndarray
    metrics: dict
    confusion_matrix: "object"
    classification_report: "object"
    feature_importances: np.ndarray


def train_random_forest(data: PreparedDataset, config: RFConfig) -> RFResult:
    model = RandomForestClassifier(
        n_estimators=config.n_estimators,
        max_depth=config.max_depth,
        min_samples_split=config.min_samples_split,
        min_samples_leaf=config.min_samples_leaf,
        max_features=config.max_features,
        criterion=config.criterion,
        class_weight=config.class_weight,
        random_state=config.random_state,
        n_jobs=-1,
    )
    model.fit(data.x_train_scaled, data.y_train)

    y_pred = model.predict(data.x_test_scaled)
    y_proba = model.predict_proba(data.x_test_scaled)

    return RFResult(
        model=model,
        y_pred=y_pred,
        y_proba=y_proba,
        metrics=summary_metrics(data.y_test, y_pred),
        confusion_matrix=confusion_matrix_df(data.y_test, y_pred, data.class_labels),
        classification_report=classification_report_df(data.y_test, y_pred, data.class_labels),
        feature_importances=model.feature_importances_,
    )
