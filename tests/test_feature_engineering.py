import pandas as pd
import pytest

from hdb_analysis.feature_engineering import MonthIndexTransformer


@pytest.mark.parametrize(
    "date, expected",
    [
        ("2017-01", 0),
        ("2017-02", 1),
        ("2018-01", 12),
        ("2020-06", 41),
        ("2026-12", 119),
    ],
)
def test_month_index_transformer(date: str, expected: int) -> None:
    """Check that transaction dates produce the correct month index"""
    X = pd.DataFrame({"month": [date]})

    transformer = MonthIndexTransformer()
    result = transformer.fit_transform(X)

    assert result.shape == (1, 1)
    assert result[0, 0] == expected
