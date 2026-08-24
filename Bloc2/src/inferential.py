"""Tests statistiques simples entre les profils avec et sans diabète déclaré."""

import pandas as pd
from scipy.stats import chi2_contingency, ttest_ind

from config import (
    BINARY_COLUMNS,
    CONTINUOUS_COLUMNS,
    ORDINAL_COLUMNS,
    SETTINGS,
    TARGET,
    VARIABLE_LABELS,
)
from utils.io_utils import save_dataframe


def continuous_tests(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Compare les moyennes des deux groupes avec le test t de Welch."""
    rows = []

    for column in CONTINUOUS_COLUMNS:
        group_zero = dataframe.loc[dataframe[TARGET] == 0, column].dropna()
        group_one = dataframe.loc[dataframe[TARGET] == 1, column].dropna()
        if len(group_zero) < 2 or len(group_one) < 2:
            continue

        result = ttest_ind(
            group_zero,
            group_one,
            equal_var=False,
            nan_policy="omit",
        )

        rows.append({
            "variable": column,
            "label": VARIABLE_LABELS[column],
            "n_without_reported_diagnosis": int(len(group_zero)),
            "n_with_reported_diagnosis": int(len(group_one)),
            "mean_without_reported_diagnosis": float(group_zero.mean()),
            "mean_with_reported_diagnosis": float(group_one.mean()),
            "test": "Test t de Welch",
            "statistic": float(result.statistic),
            "p_value": float(result.pvalue),
            "significant": bool(result.pvalue < SETTINGS.alpha),
        })

    return pd.DataFrame(rows)


def categorical_tests(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Teste l'association entre chaque variable catégorielle et la cible avec le Chi-deux."""
    rows = []

    for column in ORDINAL_COLUMNS + BINARY_COLUMNS:
        subset = dataframe[[column, TARGET]].dropna()
        contingency = pd.crosstab(subset[column], subset[TARGET])
        if contingency.shape[0] < 2 or contingency.shape[1] < 2:
            continue

        chi_square, p_value, degrees, _ = chi2_contingency(contingency)
        rows.append({
            "variable": column,
            "label": VARIABLE_LABELS[column],
            "n": int(contingency.to_numpy().sum()),
            "categories": int(contingency.shape[0]),
            "test": "Chi-deux d'indépendance",
            "statistic": float(chi_square),
            "degrees_of_freedom": int(degrees),
            "p_value": float(p_value),
            "significant": bool(p_value < SETTINGS.alpha),
        })

    return pd.DataFrame(rows)


def run_inferential(dataframe: pd.DataFrame) -> dict:
    """Exécute et enregistre les deux familles de tests retenues."""
    continuous = continuous_tests(dataframe)
    categorical = categorical_tests(dataframe)

    save_dataframe(continuous, SETTINGS.tables_dir / "continuous_tests.csv")
    save_dataframe(categorical, SETTINGS.tables_dir / "categorical_tests.csv")

    return {"continuous": continuous, "categorical": categorical}
