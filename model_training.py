import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split

from hdb_analysis.data import PROJECT_ROOT
from hdb_analysis.modelling import (
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    build_glm_search,
    build_lgbm_search,
)


def main() -> None:
    """Train and tune GLM and LGBM models."""

    df = pd.read_parquet(PROJECT_ROOT / "data" / "hdb_cleaned.parquet")

    features = [
        "month",
        *CATEGORICAL_FEATURES,
        *NUMERICAL_FEATURES,
    ]

    X = df[features]
    y = df["resale_price"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    y_train_log = np.log(y_train)

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    for name, search in [
        ("glm", build_glm_search(cv=cv)),
        ("lgbm", build_lgbm_search(cv=cv)),
    ]:
        print(f"Training {name}...")

        search.fit(X_train, y_train_log)

        print(f"Best parameters: {search.best_params_}")
        print(f"CV log-price RMSE: {-search.best_score_:.4f}")

        joblib.dump(
            search.best_estimator_,
            output_dir / f"{name}_model.joblib",
        )

        pd.DataFrame(search.cv_results_).to_csv(
            output_dir / f"{name}_cv_results.csv",
            index=False,
        )

    X_val.assign(resale_price=y_val).to_parquet(
        output_dir / "validation.parquet",
        index=False,
    )


if __name__ == "__main__":
    main()
