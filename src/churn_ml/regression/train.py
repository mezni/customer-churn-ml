from pathlib import Path

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parents[3]

DATA_PATH = ROOT_DIR / "data" / "interim" / "telco_customer_cleaned.csv"

FEATURES = [
    "tenure",
    "service_count",
]

TARGET = "MonthlyCharges"


def train_regression_model(df: pd.DataFrame):
    required_columns = FEATURES + [TARGET]

    missing = set(required_columns) - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    data = df[required_columns].copy()

    data = data.dropna()

    if len(data) < 5:
        raise ValueError("Not enough records to train the model")

    X = data[FEATURES]
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
    )

    model = LinearRegression()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = {
        "mae": mean_absolute_error(y_test, predictions),
        "mse": mean_squared_error(y_test, predictions),
        "rmse": mean_squared_error(
            y_test,
            predictions,
        )
        ** 0.5,
        "r2": r2_score(y_test, predictions),
    }

    return model, metrics


def main():
    df = pd.read_csv(DATA_PATH)

    # Create deterministic engineered features.
    from churn_ml.features.engineering import (
        create_customer_features,
    )

    df = create_customer_features(df)

    model, metrics = train_regression_model(df)

    print("Regression model evaluation")

    for name, value in metrics.items():
        print(f"{name.upper()}: {value:.4f}")

    print("\nModel coefficients:")

    for feature, coefficient in zip(
        FEATURES,
        model.coef_,
    ):
        print(f"{feature}: {coefficient:.4f}")

    print(f"Intercept: {model.intercept_:.4f}")


if __name__ == "__main__":
    main()
