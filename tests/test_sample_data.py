from src.sample_data import load_sample_data


def test_load_sample_data_has_expected_shape():
    df = load_sample_data()
    assert "status" in df.columns
    assert len(df) > 0
    assert df["status"].nunique() >= 2
