import pandas as pd
import pytest

from churn_ml.classification.decision_tree import (
    train_decision_tree,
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


def test_decision_tree_trains(classification_data):
    model, metrics, features = train_decision_tree(classification_data)

    assert model is not None
    assert len(features) == 3
    assert "test_accuracy" in metrics
    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1" in metrics


def test_feature_importances(classification_data):
    model, _, _ = train_decision_tree(classification_data)

    assert len(model.feature_importances_) == 3
    assert sum(model.feature_importances_) == pytest.approx(1.0)


def test_confusion_matrix_shape(classification_data):
    _, metrics, _ = train_decision_tree(classification_data)

    assert metrics["confusion_matrix"].shape == (2, 2)


def test_missing_columns_raise_error():
    df = pd.DataFrame(
        {
            "tenure": [1, 2, 3],
        }
    )

    with pytest.raises(ValueError):
        train_decision_tree(df)


def test_invalid_target_raises_error(classification_data):
    classification_data.loc[0, "Churn"] = "Unknown"

    with pytest.raises(ValueError):
        train_decision_tree(classification_data)
