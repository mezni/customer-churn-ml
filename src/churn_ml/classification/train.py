from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parents[3]

DATA_PATH = ROOT_DIR / "data" / "interim" / "telco_customer_cleaned.csv"

FEATURES = [
    "tenure",
    "MonthlyCharges",
    "service_count",
]

TARGET = "Churn"


def train_classification_model(df: pd.DataFrame):
    required_columns = FEATURES + [TARGET]

    missing = set(required_columns) - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    data = df[required_columns].copy()

    data = data.dropna()

    if len(data) < 5:
        raise ValueError("Not enough records to train the model")

    X = data[FEATURES]
    y = data[TARGET].map({"No": 0, "Yes": 1})

    if y.isna().any():
        raise ValueError("Invalid Churn labels")

    if y.nunique() != 2:
        raise ValueError("Both churn classes are required")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    model = LogisticRegression(
        max_iter=1000,
        random_state=42,
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test,
            predictions,
            zero_division=0,
        ),
        "recall": recall_score(
            y_test,
            predictions,
            zero_division=0,
        ),
        "f1": f1_score(
            y_test,
            predictions,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            y_test,
            predictions,
        ),
        "classification_report": classification_report(
            y_test,
            predictions,
            zero_division=0,
        ),
    }

    return model, metrics, probabilities


def main():
    df = pd.read_csv(DATA_PATH)

    from churn_ml.features.engineering import (
        create_customer_features,
    )

    df = create_customer_features(df)

    model, metrics, probabilities = train_classification_model(df)

    print("Classification evaluation")

    for name, value in metrics.items():
        if name not in {
            "confusion_matrix",
            "classification_report",
        }:
            print(f"{name.upper()}: {value:.4f}")

    print("\nConfusion matrix:")
    print(metrics["confusion_matrix"])

    print("\nClassification report:")
    print(metrics["classification_report"])

    print("\nFirst five churn probabilities:")
    print(probabilities[:5])


if __name__ == "__main__":
    main()
