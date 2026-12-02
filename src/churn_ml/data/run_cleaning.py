from pathlib import Path

from churn_ml.data.cleaning import (
    clean_customer_data,
    validate_customer_data,
)
from churn_ml.data.loader import load_customer_data

PROJECT_ROOT = Path(__file__).resolve().parents[3]

RAW_PATH = PROJECT_ROOT / "data" / "raw" / "telco_customer_churn.csv"

OUTPUT_PATH = PROJECT_ROOT / "data" / "interim" / "telco_customer_cleaned.csv"


def main() -> None:
    # 1. Load raw data
    raw_df = load_customer_data(RAW_PATH)

    print("Raw dataset:", raw_df.shape)

    # 2. Clean data
    cleaned_df = clean_customer_data(raw_df)

    # 3. Validate data
    validate_customer_data(cleaned_df)

    # 4. Save interim data
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    cleaned_df.to_csv(OUTPUT_PATH, index=False)

    print("Cleaned dataset:", cleaned_df.shape)
    print(f"Saved dataset: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
