import pandas as pd
from sklearn.model_selection import train_test_split


def split_dataset(
    df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
):
    if "Churn" not in df.columns:
        raise ValueError("Dataset must contain Churn column")

    if "customerID" in df.columns:
        X = df.drop(columns=["Churn", "customerID"])
    else:
        X = df.drop(columns=["Churn"])

    y = df["Churn"].map({"No": 0, "Yes": 1})

    if y.isna().any():
        raise ValueError("Churn contains invalid target values")

    if y.nunique() != 2:
        raise ValueError("Churn must contain both target classes")

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    return X_train, X_test, y_train, y_test
