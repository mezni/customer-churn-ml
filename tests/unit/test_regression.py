import pandas as pd
import pytest

from churn_ml.regression.train import (
    train_regression_model,
)


@pytest.fixture
def regression_data():
    return pd.DataFrame(
        {
            "tenure": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "service_count": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
            "MonthlyCharges": [
                30,
                35,
                40,
                45,
                50,
                55,
                60,
                65,
                70,
                75,
            ],
        }
    )


def test_model_trains(regression_data):
    model, metrics = train_regression_model(regression_data)

    assert model is not None
    assert "mae" in metrics
    assert "mse" in metrics
    assert "rmse" in metrics
    assert "r2" in metrics


def test_metrics_are_non_negative(regression_data):
    _, metrics = train_regression_model(regression_data)

    assert metrics["mae"] >= 0
    assert metrics["mse"] >= 0
    assert metrics["rmse"] >= 0


def test_missing_columns_raise_error():
    df = pd.DataFrame(
        {
            "tenure": [1, 2, 3],
        }
    )

    with pytest.raises(ValueError):
        train_regression_model(df)


def test_insufficient_records_raise_error():
    df = pd.DataFrame(
        {
            "tenure": [1, 2, 3],
            "service_count": [1, 2, 3],
            "MonthlyCharges": [30, 40, 50],
        }
    )

    with pytest.raises(ValueError):
        train_regression_model(df)
