import pandas as pd

"""Remove redundant columns from the preprocessed dataset."""


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=["storey_range", "remaining_lease"])
