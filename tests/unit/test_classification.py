import pandas as pd
import pytest

from churn_ml.classification.train import (
    train_classification_model,
)


@pytest.fixture
def classification_data():
    return pd.DataFrame(
        {
            "tenure": list(range(1, 101)),
            "MonthlyCharges": [30 + (i % 50) for i in range(100)],
            "service_count": [i % 8 for i in range(100)],
            "Churn": ["No"] * 75 + ["Yes"] * 25,
        }
    )


def test_model_trains(classification_data):
    model, metrics, probabilities = train_classification_model(classification_data)

    assert model is not None
    assert "accuracy" in metrics
    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1" in metrics
    assert len(probabilities) == 20


def test_probabilities_are_between_zero_and_one(
    classification_data,
):
    _, _, probabilities = train_classification_model(classification_data)

    assert (probabilities >= 0).all()
    assert (probabilities <= 1).all()


def test_confusion_matrix_shape(classification_data):
    _, metrics, _ = train_classification_model(classification_data)

    assert metrics["confusion_matrix"].shape == (2, 2)


def test_missing_columns_raise_error():
    df = pd.DataFrame(
        {
            "tenure": [1, 2, 3],
        }
    )

    with pytest.raises(ValueError):
        train_classification_model(df)


def test_invalid_churn_label_raises_error(
    classification_data,
):
    classification_data.loc[0, "Churn"] = "Unknown"

    with pytest.raises(ValueError):
        train_classification_model(classification_data)
