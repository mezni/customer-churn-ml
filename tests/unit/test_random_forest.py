import numpy as np
import pandas as pd
import pytest

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


@pytest.fixture
def sample_data():
    X = pd.DataFrame(
        {
            "tenure": [
                1,
                2,
                5,
                8,
                12,
                15,
                20,
                24,
                30,
                36,
                40,
                48,
                50,
                55,
                60,
                65,
            ],
            "MonthlyCharges": [
                80,
                90,
                75,
                85,
                70,
                65,
                60,
                55,
                50,
                45,
                40,
                35,
                30,
                25,
                20,
                15,
            ],
            "service_count": [
                1,
                1,
                2,
                2,
                3,
                3,
                4,
                4,
                5,
                5,
                6,
                6,
                7,
                7,
                8,
                8,
            ],
        }
    )

    y = pd.Series([1, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0])

    return X, y


def test_random_forest_training(sample_data):
    X, y = sample_data

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=50,
        max_depth=5,
        random_state=42,
        oob_score=True,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    assert len(predictions) == len(y_test)
    assert set(predictions).issubset({0, 1})


def test_random_forest_probabilities(sample_data):
    X, y = sample_data

    model = RandomForestClassifier(
        n_estimators=50,
        random_state=42,
    )

    model.fit(X, y)

    probabilities = model.predict_proba(X)

    assert probabilities.shape == (len(X), 2)
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)


def test_feature_importance_sums_to_one(sample_data):
    X, y = sample_data

    model = RandomForestClassifier(
        n_estimators=50,
        random_state=42,
    )

    model.fit(X, y)

    assert sum(model.feature_importances_) == pytest.approx(1.0)


def test_random_forest_number_of_trees(sample_data):
    X, y = sample_data

    model = RandomForestClassifier(
        n_estimators=50,
        random_state=42,
    )

    model.fit(X, y)

    assert len(model.estimators_) == 50
