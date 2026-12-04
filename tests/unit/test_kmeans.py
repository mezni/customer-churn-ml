import numpy as np
import pandas as pd
import pytest

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from churn_ml.clustering.kmeans import evaluate_cluster_counts


@pytest.fixture
def sample_data():
    return pd.DataFrame(
        {
            "tenure": [
                1,
                2,
                3,
                4,
                5,
                40,
                42,
                45,
                48,
                50,
                65,
                67,
                68,
                70,
                72,
            ],
            "MonthlyCharges": [
                90,
                85,
                95,
                88,
                92,
                50,
                55,
                48,
                52,
                45,
                25,
                30,
                20,
                28,
                22,
            ],
            "service_count": [
                1,
                1,
                2,
                1,
                2,
                4,
                5,
                4,
                5,
                4,
                7,
                8,
                7,
                8,
                7,
            ],
        }
    )


def test_kmeans_creates_expected_number_of_clusters(
    sample_data,
):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(sample_data)

    model = KMeans(
        n_clusters=3,
        n_init=10,
        random_state=42,
    )

    labels = model.fit_predict(X_scaled)

    assert len(labels) == len(sample_data)
    assert len(np.unique(labels)) == 3


def test_kmeans_inertia_is_non_negative(sample_data):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(sample_data)

    model = KMeans(
        n_clusters=3,
        n_init=10,
        random_state=42,
    )

    model.fit(X_scaled)

    assert model.inertia_ >= 0


def test_cluster_evaluation_returns_metrics(sample_data):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(sample_data)

    results = evaluate_cluster_counts(
        X_scaled,
        cluster_counts=range(2, 5),
    )

    assert len(results) == 3

    for result in results:
        assert result["inertia"] >= 0
        assert -1 <= result["silhouette_score"] <= 1


def test_kmeans_reproducibility(sample_data):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(sample_data)

    first = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10,
    ).fit_predict(X_scaled)

    second = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10,
    ).fit_predict(X_scaled)

    np.testing.assert_array_equal(first, second)


def test_kmeans_rejects_one_cluster():
    from churn_ml.clustering.kmeans import (
        train_customer_segmentation,
    )

    with pytest.raises(ValueError):
        train_customer_segmentation(n_clusters=1)
