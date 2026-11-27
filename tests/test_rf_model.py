from src.preprocessing import prepare_dataset
from src.rf_model import RFConfig, train_random_forest


def test_train_random_forest_on_separable_data(synthetic_df):
    prepared = prepare_dataset(
        synthetic_df, target_col="status", feature_cols=["feature_1", "feature_2"],
        datetime_col="timestamp", test_size=0.3, random_state=0,
    )
    result = train_random_forest(prepared, RFConfig(n_estimators=20, random_state=0))

    assert result.metrics["Accuracy"] >= 0.9
    assert len(result.feature_importances) == 2
    assert result.y_proba.shape == (len(prepared.y_test), prepared.num_classes)
    assert set(result.confusion_matrix.index) == set(prepared.class_labels)
