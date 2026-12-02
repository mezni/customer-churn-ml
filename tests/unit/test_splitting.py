import pandas as pd
import pytest

from churn_ml.data.splitting import split_dataset


@pytest.fixture
def sample_data():
    return pd.DataFrame(
        {
            "customerID": [f"C{i}" for i in range(100)],
            "tenure": list(range(100)),
            "MonthlyCharges": [50.0 + i for i in range(100)],
            "Churn": ["No"] * 75 + ["Yes"] * 25,
        }
    )


def test_split_shapes(sample_data):
    X_train, X_test, y_train, y_test = split_dataset(sample_data)

    assert len(X_train) == 80
    assert len(X_test) == 20
    assert len(y_train) == 80
    assert len(y_test) == 20


def test_customer_id_is_removed(sample_data):
    X_train, X_test, _, _ = split_dataset(sample_data)

    assert "customerID" not in X_train.columns
    assert "customerID" not in X_test.columns


def test_target_mapping(sample_data):
    _, _, y_train, y_test = split_dataset(sample_data)

    assert set(y_train.unique()) == {0, 1}
    assert set(y_test.unique()) == {0, 1}


def test_stratification(sample_data):
    _, _, y_train, y_test = split_dataset(sample_data)

    train_ratio = y_train.mean()
    test_ratio = y_test.mean()

    assert abs(train_ratio - test_ratio) < 0.01


def test_reproducibility(sample_data):
    first = split_dataset(sample_data)
    second = split_dataset(sample_data)

    pd.testing.assert_frame_equal(first[0], second[0])
    pd.testing.assert_frame_equal(first[1], second[1])


def test_invalid_target(sample_data):
    sample_data.loc[0, "Churn"] = "Unknown"

    with pytest.raises(ValueError):
        split_dataset(sample_data)


def test_missing_target_column(sample_data):
    sample_data = sample_data.drop(columns=["Churn"])

    with pytest.raises(ValueError):
        split_dataset(sample_data)
