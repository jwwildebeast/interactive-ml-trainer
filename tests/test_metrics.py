import numpy as np

from src.metrics import summary_metrics, confusion_matrix_df, classification_report_df, roc_curves


def test_summary_metrics_perfect_prediction():
    y_true = np.array([0, 1, 0, 1])
    metrics = summary_metrics(y_true, y_true)
    assert metrics["Accuracy"] == 1.0
    assert metrics["F1"] == 1.0


def test_confusion_matrix_df_shape_and_labels():
    y_true = np.array([0, 1, 1, 0])
    y_pred = np.array([0, 1, 0, 0])
    cm = confusion_matrix_df(y_true, y_pred, ["a", "b"])
    assert list(cm.index) == ["a", "b"]
    assert cm.loc["a", "a"] == 2
    assert cm.loc["b", "a"] == 1


def test_classification_report_df_has_class_rows():
    y_true = np.array([0, 1, 1, 0])
    y_pred = np.array([0, 1, 1, 0])
    report = classification_report_df(y_true, y_pred, ["a", "b"])
    assert "a" in report.index and "b" in report.index
    assert report.loc["a", "precision"] == 1.0


def test_roc_curves_returns_one_entry_per_class():
    y_true = np.array([0, 1, 0, 1])
    y_proba = np.array([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.1, 0.9]])
    curves = roc_curves(y_true, y_proba, num_classes=2)
    assert set(curves.keys()) == {0, 1}
    for fpr, tpr, auc_val in curves.values():
        assert 0.0 <= auc_val <= 1.0
