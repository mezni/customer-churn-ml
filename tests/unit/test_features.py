import pandas as pd
import pytest

from churn_ml.features.engineering import (
    create_customer_features,
    prepare_features_and_target,
)


@pytest.fixture
def customer_data():
    return pd.DataFrame(
        {
            "customerID": ["C001", "C002", "C003"],
            "tenure": [3, 18, 60],
            "PhoneService": ["Yes", "Yes", "No"],
            "MultipleLines": ["No", "Yes", "No phone service"],
            "OnlineSecurity": ["No", "Yes", "No internet service"],
            "OnlineBackup": ["No", "Yes", "No internet service"],
            "DeviceProtection": ["No", "Yes", "No internet service"],
            "TechSupport": ["No", "Yes", "No internet service"],
            "StreamingTV": ["No", "Yes", "No internet service"],
            "StreamingMovies": ["No", "Yes", "No internet service"],
            "Churn": ["Yes", "No", "No"],
        }
    )


def test_creates_tenure_group(customer_data):
    result = create_customer_features(customer_data)

    assert result["tenure_group"].tolist() == [
        "New",
        "Short",
        "Long",
    ]


def test_creates_service_count(customer_data):
    result = create_customer_features(customer_data)

    assert result["service_count"].tolist() == [
        1,
        8,
        0,
    ]


def test_preserves_original_data(customer_data):
    original_columns = customer_data.columns.tolist()

    create_customer_features(customer_data)

    assert customer_data.columns.tolist() == original_columns


def test_separates_features_and_target(customer_data):
    X, y = prepare_features_and_target(customer_data)

    assert "Churn" not in X.columns
    assert "customerID" not in X.columns

    assert y.tolist() == [1, 0, 0]


def test_rejects_invalid_target(customer_data):
    customer_data.loc[0, "Churn"] = "Unknown"

    with pytest.raises(ValueError, match="Invalid churn"):
        prepare_features_and_target(customer_data)
