from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from churn_ml.features.engineering import create_customer_features


ROOT_DIR = Path(__file__).resolve().parents[3]

DATA_PATH = ROOT_DIR / "data" / "interim" / "telco_customer_cleaned.csv"

OUTPUT_PATH = ROOT_DIR / "data" / "processed" / "customer_segments.csv"

FEATURES = [
    "tenure",
    "MonthlyCharges",
    "service_count",
]


def load_customer_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df = create_customer_features(df)

    missing = set(FEATURES) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    # Churn is deliberately excluded from clustering features.
    df = df.dropna(subset=FEATURES).copy()

    return df


def evaluate_cluster_counts(
    X_scaled,
    cluster_counts: range = range(2, 9),
) -> list[dict]:
    results = []

    for k in cluster_counts:
        if k >= len(X_scaled):
            continue

        model = KMeans(
            n_clusters=k,
            init="k-means++",
            n_init=10,
            max_iter=300,
            random_state=42,
        )

        labels = model.fit_predict(X_scaled)

        score = silhouette_score(X_scaled, labels)

        results.append(
            {
                "k": k,
                "inertia": model.inertia_,
                "silhouette_score": score,
            }
        )

    return results


def train_customer_segmentation(
    n_clusters: int = 3,
) -> dict:
    if n_clusters < 2:
        raise ValueError("n_clusters must be at least 2")

    df = load_customer_data()

    X = df[FEATURES]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    if n_clusters >= len(X_scaled):
        raise ValueError("n_clusters must be smaller than the number of customers")

    model = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        n_init=10,
        max_iter=300,
        random_state=42,
    )

    labels = model.fit_predict(X_scaled)

    score = silhouette_score(X_scaled, labels)

    df["segment"] = labels

    # Summarize customer profiles in original feature units.
    profiles = df.groupby("segment")[FEATURES].mean().round(2)

    segment_sizes = df["segment"].value_counts().sort_index()

    # Churn is used only after clustering for business analysis.
    if "Churn" in df.columns:
        churn_analysis = (
            df.groupby("segment")["Churn"]
            .apply(lambda values: (values == "Yes").mean())
            .mul(100)
            .round(2)
        )
    else:
        churn_analysis = None

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(OUTPUT_PATH, index=False)

    return {
        "model": model,
        "scaler": scaler,
        "labels": labels,
        "inertia": model.inertia_,
        "silhouette_score": score,
        "profiles": profiles,
        "segment_sizes": segment_sizes,
        "churn_rate_by_segment": churn_analysis,
        "output_path": OUTPUT_PATH,
    }


if __name__ == "__main__":
    df = load_customer_data()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[FEATURES])

    print("\nCluster evaluation")

    for result in evaluate_cluster_counts(X_scaled):
        print(result)

    result = train_customer_segmentation(n_clusters=3)

    print("\nSilhouette score:")
    print(result["silhouette_score"])

    print("\nCustomer profiles:")
    print(result["profiles"])

    print("\nSegment sizes:")
    print(result["segment_sizes"])

    print("\nChurn rate by segment:")
    print(result["churn_rate_by_segment"])
