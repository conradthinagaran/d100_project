import pandas as pd


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Remove redundant columns from the preprocessed dataset."""
    return df.drop(columns=["storey_range", "remaining_lease"])
