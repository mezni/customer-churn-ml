import pandas as pd


SERVICE_COLUMNS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def create_customer_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create business-oriented features from customer data.
    """

    engineered = df.copy()

    # Validate required input columns
    required_columns = ["tenure", *SERVICE_COLUMNS]

    missing = [
        column for column in required_columns if column not in engineered.columns
    ]

    if missing:
        raise ValueError(f"Missing required features: {missing}")

    # Feature 1: Customer tenure group
    engineered["tenure_group"] = pd.cut(
        engineered["tenure"],
        bins=[-1, 12, 24, 48, float("inf")],
        labels=[
            "New",
            "Short",
            "Medium",
            "Long",
        ],
    )

    # Feature 2: Number of subscribed services
    engineered["service_count"] = engineered[SERVICE_COLUMNS].eq("Yes").sum(axis=1)

    return engineered


def prepare_features_and_target(
    df: pd.DataFrame,
):
    """
    Separate model inputs from the target.
    """

    if "Churn" not in df.columns:
        raise ValueError("Target column Churn is missing")

    if "customerID" not in df.columns:
        raise ValueError("customerID column is missing")

    X = df.drop(columns=["Churn", "customerID"])

    y = df["Churn"].map(
        {
            "No": 0,
            "Yes": 1,
        }
    )

    if y.isna().any():
        raise ValueError("Invalid churn labels detected")

    return X, y
