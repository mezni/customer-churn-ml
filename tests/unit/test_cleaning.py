import pandas as pd
import pytest

from churn_ml.data.cleaning import (
    clean_customer_data,
    validate_customer_data,
)


@pytest.fixture
def customer_data():
    return pd.DataFrame(
        {
            "customerID": ["C001", "C002", "C003"],
            "tenure": [3, 48, 12],
            "MonthlyCharges": [85.5, 45.2, 75.0],
            "TotalCharges": ["256.5", "2170.0", ""],
            "Churn": [" yes ", "NO", "Yes"],
        }
    )


def test_cleaning_normalizes_churn(customer_data):
    cleaned = clean_customer_data(customer_data)

    assert cleaned["Churn"].tolist() == [
        "Yes",
        "No",
        "Yes",
    ]


def test_cleaning_converts_total_charges(customer_data):
    cleaned = clean_customer_data(customer_data)

    assert pd.api.types.is_numeric_dtype(cleaned["TotalCharges"])

    assert pd.isna(cleaned.loc[2, "TotalCharges"])


def test_cleaning_removes_exact_duplicates(customer_data):
    duplicated = pd.concat(
        [customer_data, customer_data.iloc[[0]]],
        ignore_index=True,
    )

    cleaned = clean_customer_data(duplicated)

    assert len(cleaned) == 3


def test_validation_accepts_valid_data(customer_data):
    cleaned = clean_customer_data(customer_data)

    validate_customer_data(cleaned)


def test_validation_rejects_negative_tenure(customer_data):
    customer_data.loc[0, "tenure"] = -5

    cleaned = clean_customer_data(customer_data)

    with pytest.raises(ValueError, match="negative"):
        validate_customer_data(cleaned)
