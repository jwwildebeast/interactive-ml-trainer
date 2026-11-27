import numpy as np
import pandas as pd

from src.metrics import confusion_matrix_df, roc_curves
from src.plotting import (
    class_balance_chart,
    confusion_matrix_heatmap,
    feature_importance_chart,
    roc_curve_chart,
    training_curve_chart,
    model_comparison_chart,
)


def test_class_balance_chart_has_one_bar_per_class():
    labels = pd.Series(["a", "a", "b", "c", "c", "c"])
    fig = class_balance_chart(labels, ["a", "b", "c"])
    assert list(fig.data[0].x) == ["a", "b", "c"]
    assert list(fig.data[0].y) == [2, 1, 3]


def test_confusion_matrix_heatmap_shape():
    y_true = np.array([0, 1, 1, 0])
    y_pred = np.array([0, 1, 0, 0])
    cm_df = confusion_matrix_df(y_true, y_pred, ["a", "b"])
    fig = confusion_matrix_heatmap(cm_df)
    assert fig.data[0].z.shape == (2, 2)


def test_feature_importance_chart_orders_by_magnitude():
    importances = np.array([0.1, 0.5, 0.2])
    fig = feature_importance_chart(importances, ["f1", "f2", "f3"], top_n=3)
    # horizontal bar, largest value should be the last (top of chart) entry
    assert fig.data[0].y[-1] == "f2"


def test_roc_curve_chart_has_a_trace_per_class_plus_chance_line():
    y_true = np.array([0, 1, 0, 1])
    y_proba = np.array([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.1, 0.9]])
    curves = roc_curves(y_true, y_proba, num_classes=2)
    fig = roc_curve_chart(curves, ["a", "b"])
    assert len(fig.data) == 3  # 2 classes + chance line


def test_training_curve_chart_has_train_and_val_series():
    fig = training_curve_chart([0.5, 0.3, 0.2], [0.6, 0.4, 0.35], "Loss")
    assert len(fig.data) == 2
    assert fig.data[0].name == "Train"
    assert fig.data[1].name == "Validation"


def test_model_comparison_chart_has_one_series_per_model():
    fig = model_comparison_chart({
        "Random Forest": {"Accuracy": 0.9, "F1": 0.88},
        "LSTM": {"Accuracy": 0.85, "F1": 0.84},
    })
    assert len(fig.data) == 2
    assert {t.name for t in fig.data} == {"Random Forest", "LSTM"}
