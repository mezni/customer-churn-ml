from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from churn_ml.features.engineering import create_customer_features


ROOT_DIR = Path(__file__).resolve().parents[3]

DATA_PATH = ROOT_DIR / "data" / "interim" / "telco_customer_cleaned.csv"

FEATURES = [
    "tenure",
    "MonthlyCharges",
    "service_count",
]

TARGET = "Churn"


def load_dataset() -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(DATA_PATH)
    df = create_customer_features(df)

    required_columns = FEATURES + [TARGET]
    missing = set(required_columns) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    df = df[required_columns].copy()

    df[TARGET] = df[TARGET].map({"No": 0, "Yes": 1})

    if df[TARGET].isna().any():
        raise ValueError("Invalid or missing churn labels")

    df = df.dropna(subset=FEATURES + [TARGET])

    X = df[FEATURES]
    y = df[TARGET].astype(int)

    return X, y


def train_random_forest() -> dict:
    X, y = load_dataset()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=10,
        min_samples_leaf=5,
        max_features="sqrt",
        bootstrap=True,
        oob_score=True,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)

    metrics = {
        "train_accuracy": accuracy_score(y_train, train_predictions),
        "test_accuracy": accuracy_score(y_test, test_predictions),
        "precision": precision_score(y_test, test_predictions, zero_division=0),
        "recall": recall_score(y_test, test_predictions, zero_division=0),
        "f1": f1_score(y_test, test_predictions, zero_division=0),
        "oob_score": model.oob_score_,
        "confusion_matrix": confusion_matrix(y_test, test_predictions).tolist(),
        "classification_report": classification_report(
            y_test,
            test_predictions,
            zero_division=0,
        ),
        "feature_importance": dict(zip(FEATURES, model.feature_importances_)),
    }

    return {
        "model": model,
        "metrics": metrics,
    }


if __name__ == "__main__":
    result = train_random_forest()

    print("\nRandom Forest Evaluation")

    for metric, value in result["metrics"].items():
        print(f"\n{metric}:")
        print(value)
