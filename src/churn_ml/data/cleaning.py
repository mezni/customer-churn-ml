import pandas as pd

NUMERIC_COLUMNS = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

STRING_COLUMNS = [
    "customerID",
    "Contract",
    "PaymentMethod",
    "InternetService",
    "TechSupport",
    "Churn",
]


def clean_customer_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize and clean the customer dataset.

    This function does not perform statistical imputation
    or automatically remove outliers.
    """

    if df.empty:
        raise ValueError("Dataset cannot be empty")

    cleaned = df.copy()

    # Normalize column names
    cleaned.columns = cleaned.columns.str.strip()

    # Normalize string values
    for column in STRING_COLUMNS:
        if column in cleaned.columns:
            cleaned[column] = cleaned[column].astype("string").str.strip()

    # Normalize churn labels
    if "Churn" in cleaned.columns:
        cleaned["Churn"] = cleaned["Churn"].str.title()

    # Convert numerical columns
    for column in NUMERIC_COLUMNS:
        if column in cleaned.columns:
            cleaned[column] = pd.to_numeric(
                cleaned[column],
                errors="coerce",
            )

    # Remove exact duplicate records
    cleaned = cleaned.drop_duplicates()

    return cleaned.reset_index(drop=True)


def validate_customer_data(df: pd.DataFrame) -> None:
    """
    Validate the cleaned customer dataset.
    """

    required_columns = [
        "customerID",
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "Churn",
    ]

    missing_columns = [
        column for column in required_columns if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    if df.empty:
        raise ValueError("Dataset cannot be empty")

    # Customer identifiers must be present and unique
    if df["customerID"].isna().any():
        raise ValueError("Customer IDs cannot be missing")

    if df["customerID"].duplicated().any():
        raise ValueError("Duplicate customer IDs detected")

    # Validate tenure
    if df["tenure"].isna().any():
        raise ValueError("Tenure cannot be missing")

    if (df["tenure"] < 0).any():
        raise ValueError("Tenure cannot be negative")

    # Validate monthly charges
    if df["MonthlyCharges"].isna().any():
        raise ValueError("MonthlyCharges cannot be missing")

    if (df["MonthlyCharges"] < 0).any():
        raise ValueError("MonthlyCharges cannot be negative")

    # TotalCharges can be missing for now.
    # Its missing-value strategy will be investigated separately.

    # Validate target
    valid_labels = {"Yes", "No"}

    if df["Churn"].isna().any():
        raise ValueError("Churn labels cannot be missing")

    if not df["Churn"].isin(valid_labels).all():
        raise ValueError("Invalid churn labels detected")
