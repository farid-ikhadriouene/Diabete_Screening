"""Pipelines de préparation des variables structurées."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import BINARY_FEATURES, CONTINUOUS_FEATURES, ORDINAL_FEATURES


def build_preprocessor() -> ColumnTransformer:
    numerical_features = [*CONTINUOUS_FEATURES, *ORDINAL_FEATURES]

    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(missing_values=-1.0, strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(missing_values=-1, strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numerical", numerical_pipeline, numerical_features),
            ("categorical", categorical_pipeline, BINARY_FEATURES),
        ],
        remainder="drop",
    )
