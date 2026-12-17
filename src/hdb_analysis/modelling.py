from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    SplineTransformer,
    StandardScaler,
)

from hdb_analysis.feature_engineering import MonthIndexTransformer

CATEGORICAL_FEATURES = [
    "town",
    "flat_type",
    "flat_model",
]

NUMERICAL_FEATURES = [
    "floor_area_sqm",
    "storey_midpoint",
    "remaining_lease_months",
]


def build_glm_pipeline() -> Pipeline:
    """Construct a regularised Gaussian GLM pipeline."""

    time_pipeline = Pipeline(
        [
            ("month_index", MonthIndexTransformer()),
            (
                "spline",
                SplineTransformer(
                    n_knots=5, degree=3, include_bias=False, extrapolation="linear"
                ),
            ),
            ("scaler", StandardScaler()),
        ]
    )

    lease_pipeline = Pipeline(
        [
            ("spline", SplineTransformer(n_knots=5, degree=3, include_bias=False)),
            ("scaler", StandardScaler()),
        ]
    )

    preprocessor = ColumnTransformer(
        [
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
            ("numerical", StandardScaler(), ["floor_area_sqm", "storey_midpoint"]),
            ("time", time_pipeline, ["month"]),
            ("lease", lease_pipeline, ["remaining_lease_months"]),
        ]
    )

    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("model", ElasticNet(max_iter=10000)),
        ]
    )


def build_lgbm_pipeline() -> Pipeline:
    """Construct a LightGBM regression pipeline."""

    preprocessor = ColumnTransformer(
        [
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
            ("numerical", "passthrough", NUMERICAL_FEATURES),
            ("time", MonthIndexTransformer(), ["month"]),
        ]
    )

    return Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "model",
                LGBMRegressor(
                    objective="regression",
                    random_state=42,
                    verbosity=-1,
                    n_jobs=1,
                ),
            ),
        ]
    )


def build_glm_search(cv=5) -> GridSearchCV:
    """Configure GLM hyperparameter tuning. We use MSE because we will use log prices later on - same as below"""

    param_grid = {
        "model__alpha": [0.0001, 0.001, 0.01, 0.1],
        "model__l1_ratio": [0.1, 0.5, 0.9, 1.0],
    }

    return GridSearchCV(
        estimator=build_glm_pipeline(),
        param_grid=param_grid,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=2,
    )


def build_lgbm_search(cv=5) -> RandomizedSearchCV:
    """Configure LGBM hyperparameter tuning."""

    param_distributions = {
        "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "model__n_estimators": [200, 400, 800],
        "model__num_leaves": [15, 31, 63, 127],
        "model__min_child_weight": [1, 25, 50, 100],
    }

    return RandomizedSearchCV(
        estimator=build_lgbm_pipeline(),
        param_distributions=param_distributions,
        n_iter=12,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        random_state=42,
        n_jobs=2,
    )
