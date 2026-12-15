from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "ResaleflatpricesbasedonregistrationdatefromJan2017onwards (1).csv"
)


def load_data(path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)
