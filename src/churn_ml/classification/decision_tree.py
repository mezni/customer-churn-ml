from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

ROOT_DIR = Path(__file__).resolve().parents[3]

DATA_PATH = ROOT_DIR / "data" / "interim" / "telco_customer_cleaned.csv"

FEATURES = [
    "tenure",
    "MonthlyCharges",
    "service_count",
]

TARGET = "Churn"


def train_decision_tree(df: pd.DataFrame):
    required_columns = FEATURES + [TARGET]

    missing = set(required_columns) - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    data = df[required_columns].copy().dropna()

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

    model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=5,
        min_samples_split=20,
        min_samples_leaf=10,
        random_state=42,
    )

    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)

    metrics = {
        "train_accuracy": accuracy_score(
            y_train,
            train_predictions,
        ),
        "test_accuracy": accuracy_score(
            y_test,
            test_predictions,
        ),
        "precision": precision_score(
            y_test,
            test_predictions,
            zero_division=0,
        ),
        "recall": recall_score(
            y_test,
            test_predictions,
            zero_division=0,
        ),
        "f1": f1_score(
            y_test,
            test_predictions,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            y_test,
            test_predictions,
        ),
    }

    return model, metrics, X_train.columns.tolist()


def main():
    from churn_ml.features.engineering import (
        create_customer_features,
    )

    df = pd.read_csv(DATA_PATH)
    df = create_customer_features(df)

    model, metrics, feature_names = train_decision_tree(df)

    print("Decision Tree evaluation")

    for name, value in metrics.items():
        if name != "confusion_matrix":
            print(f"{name.upper()}: {value:.4f}")

    print("\nConfusion matrix:")
    print(metrics["confusion_matrix"])

    print("\nFeature importance:")

    for feature, importance in zip(
        feature_names,
        model.feature_importances_,
    ):
        print(f"{feature}: {importance:.4f}")

    print("\nLearned tree rules:")
    print(
        export_text(
            model,
            feature_names=feature_names,
        )
    )


if __name__ == "__main__":
    main()
