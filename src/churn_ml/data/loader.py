from pathlib import Path

import pandas as pd


def load_customer_data(path: str | Path) -> pd.DataFrame:
    """
    Load the raw customer churn dataset.
    """

    file_path = Path(path)

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    return pd.read_csv(file_path)
