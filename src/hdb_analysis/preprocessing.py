import pandas as pd


def convert_month(month: pd.Series) -> pd.Series:
    """Convert months to datetime"""
    return pd.to_datetime(month, format="%Y-%m")


def convert_storey_range(storey_range: pd.Series) -> pd.Series:
    """Convert storey ranges to midpoints (e.g. 03 to 05 becomes 4)"""
    bounds = storey_range.str.split(" TO ", expand=True).astype(int)
    return bounds.mean(axis=1)


def convert_remaining_lease(remaining_lease: pd.Series) -> pd.Series:
    """Convert remaining lease duration (currently it's XX years XX months) to just a total number of months"""
    years = remaining_lease.str.extract(r"(\d+) year")[0].astype(int)
    months = remaining_lease.str.extract(r"(\d+) month")[0]
    months = months.astype("Int64").fillna(0).astype(int)

    return years * 12 + months


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Standardise data formats"""
    df = df.copy()

    df["month"] = convert_month(df["month"])
    df["storey_midpoint"] = convert_storey_range(df["storey_range"])
    df["remaining_lease_months"] = convert_remaining_lease(df["remaining_lease"])

    categorical_columns = ["town", "flat_type", "flat_model"]
    df[categorical_columns] = df[categorical_columns].astype("category")

    df[["block", "street_name"]] = df[["block", "street_name"]].astype("string")

    return df
