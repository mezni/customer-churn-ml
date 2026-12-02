from pathlib import Path

import pandas as pd

from churn_ml.features.engineering import (
    create_customer_features,
    prepare_features_and_target,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_PATH = PROJECT_ROOT / "data" / "interim" / "telco_customer_cleaned.csv"

OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "customer_features.csv"


def main() -> None:
    # Load cleaned data
    df = pd.read_csv(INPUT_PATH)

    # Create engineered features
    df = create_customer_features(df)

    # Separate features and target
    X, y = prepare_features_and_target(df)

    # Reconstruct dataset for inspection
    result = X.copy()
    result["Churn"] = y

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.to_csv(OUTPUT_PATH, index=False)

    print("Feature engineering completed")
    print("Features:", X.shape)
    print("Target:", y.shape)
    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
