"""Shared evaluation metrics for both the Random Forest and LSTM pages."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
)


def summary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "Recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "F1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def confusion_matrix_df(y_true: np.ndarray, y_pred: np.ndarray, class_labels: list[str]):
    import pandas as pd

    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_labels)))
    return pd.DataFrame(cm, index=class_labels, columns=class_labels)


def classification_report_df(y_true: np.ndarray, y_pred: np.ndarray, class_labels: list[str]):
    import pandas as pd

    report = classification_report(
        y_true, y_pred, labels=range(len(class_labels)), target_names=class_labels,
        output_dict=True, zero_division=0,
    )
    return pd.DataFrame(report).transpose()


def roc_curves(y_true: np.ndarray, y_proba: np.ndarray, num_classes: int):
    """One-vs-rest ROC curve per class. Returns {class_idx: (fpr, tpr, auc)}."""
    y_true_bin = np.eye(num_classes)[y_true]
    curves = {}
    for i in range(num_classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_proba[:, i])
        curves[i] = (fpr, tpr, auc(fpr, tpr))
    return curves
