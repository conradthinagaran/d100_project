import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class MonthIndexTransformer(TransformerMixin, BaseEstimator):
    """Convert transaction dates to months since January 2017"""

    def fit(
        self, X: pd.DataFrame, y: pd.Series | None = None
    ) -> "MonthIndexTransformer":
        """Return the transformer"""
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Convert dates into a numerical month index"""
        dates = pd.to_datetime(X.iloc[:, 0])

        month_index = (dates.dt.year - 2017) * 12 + dates.dt.month - 1

        return month_index.to_numpy().reshape(-1, 1)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """Return the transformed feature name"""
        return np.array(["month_index"])
