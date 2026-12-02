from pathlib import Path

import pandas as pd

from churn_ml.data.splitting import split_dataset
from churn_ml.features.engineering import create_customer_features


ROOT_DIR = Path(__file__).resolve().parents[3]

INPUT_PATH = ROOT_DIR / "data" / "interim" / "telco_customer_cleaned.csv"

OUTPUT_DIR = ROOT_DIR / "data" / "processed" / "splits"


def main():
    df = pd.read_csv(INPUT_PATH)

    # Create deterministic features.
    df = create_customer_features(df)

    X_train, X_test, y_train, y_test = split_dataset(df)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df = X_train.copy()
    train_df["Churn"] = y_train

    test_df = X_test.copy()
    test_df["Churn"] = y_test

    train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
    test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

    print(f"Training records: {len(X_train)}")
    print(f"Testing records: {len(X_test)}")

    print("\nTraining class distribution:")
    print(y_train.value_counts(normalize=True))

    print("\nTesting class distribution:")
    print(y_test.value_counts(normalize=True))


if __name__ == "__main__":
    main()
