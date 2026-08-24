"""Relations simples entre plusieurs variables du dataset."""

import numpy as np
import pandas as pd

from config import (
    BINARY_COLUMNS,
    CONTINUOUS_COLUMNS,
    ORDINAL_COLUMNS,
    SETTINGS,
    TARGET,
    VARIABLE_LABELS,
)
from utils.io_utils import save_dataframe


def spearman_correlation(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Calcule une matrice de corrélation de Spearman sur les variables numériques."""
    columns = [*CONTINUOUS_COLUMNS, *ORDINAL_COLUMNS, *BINARY_COLUMNS, TARGET]
    matrix = dataframe[columns].corr(method="spearman")
    matrix.to_csv(SETTINGS.tables_dir / "correlation_spearman.csv", encoding="utf-8")
    return matrix


def strongest_correlations(matrix: pd.DataFrame, minimum=0.10) -> pd.DataFrame:
    """Liste les relations dont la corrélation absolue dépasse le seuil choisi."""
    rows = []
    columns = list(matrix.columns)

    for index, first in enumerate(columns):
        for second in columns[index + 1:]:
            value = matrix.loc[first, second]
            if np.isfinite(value) and abs(value) >= minimum:
                rows.append({
                    "variable_1": first,
                    "label_1": VARIABLE_LABELS.get(first, first),
                    "variable_2": second,
                    "label_2": VARIABLE_LABELS.get(second, second),
                    "correlation": float(value),
                    "absolute_correlation": float(abs(value)),
                })

    if not rows:
        return pd.DataFrame(columns=[
            "variable_1",
            "label_1",
            "variable_2",
            "label_2",
            "correlation",
            "absolute_correlation",
        ])

    return pd.DataFrame(rows).sort_values("absolute_correlation", ascending=False)


def group_profiles(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Compare quelques indicateurs simples entre les deux groupes de la cible."""
    rows = []

    for target_value, group in dataframe.groupby(TARGET):
        for column in CONTINUOUS_COLUMNS:
            rows.append({
                "target": int(target_value),
                "variable": column,
                "label": VARIABLE_LABELS[column],
                "indicator": "mean",
                "value": float(group[column].mean()),
            })

        for column in BINARY_COLUMNS:
            rows.append({
                "target": int(target_value),
                "variable": column,
                "label": VARIABLE_LABELS[column],
                "indicator": "proportion_positive",
                "value": float(group[column].mean()),
            })

        for column in ORDINAL_COLUMNS:
            rows.append({
                "target": int(target_value),
                "variable": column,
                "label": VARIABLE_LABELS[column],
                "indicator": "median",
                "value": float(group[column].median()),
            })

    return pd.DataFrame(rows)


def run_multivariate(dataframe: pd.DataFrame) -> dict:
    """Calcule les corrélations et les profils de groupes."""
    spearman = spearman_correlation(dataframe)
    strongest = strongest_correlations(spearman)
    profiles = group_profiles(dataframe)

    save_dataframe(strongest, SETTINGS.tables_dir / "strongest_correlations.csv")
    save_dataframe(profiles, SETTINGS.tables_dir / "group_profiles.csv")

    return {
        "spearman": spearman,
        "strongest": strongest,
        "profiles": profiles,
    }
