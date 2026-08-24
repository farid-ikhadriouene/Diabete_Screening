"""Analyses descriptives simples du Bloc 2."""

import pandas as pd

from config import (
    BINARY_COLUMNS,
    CATEGORY_LABELS,
    CONTINUOUS_COLUMNS,
    ORDINAL_COLUMNS,
    SETTINGS,
    TARGET,
    VARIABLE_LABELS,
    WEIGHT,
)
from utils.io_utils import save_dataframe, save_json
from utils.statistics import weighted_mean


def dataset_overview(raw_dataframe: pd.DataFrame, analysis_dataframe: pd.DataFrame) -> dict:
    """Résumé général du dataset utilisé pour l'analyse."""
    unknown_counts = {}
    for column in CONTINUOUS_COLUMNS + ORDINAL_COLUMNS + BINARY_COLUMNS:
        unknown_counts[column] = int(analysis_dataframe[column].isna().sum())

    return {
        "rows": int(len(raw_dataframe)),
        "columns": int(raw_dataframe.shape[1]),
        "duplicate_rows": int(raw_dataframe.duplicated().sum()),
        "target_counts": {
            str(key): int(value)
            for key, value in raw_dataframe[TARGET].value_counts().sort_index().items()
        },
        "unknown_or_unavailable_by_variable": unknown_counts,
        "total_survey_weight": float(raw_dataframe[WEIGHT].sum()),
    }


def continuous_summary(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Moyenne, moyenne pondérée, médiane et dispersion des variables continues."""
    rows = []
    for column in CONTINUOUS_COLUMNS:
        series = dataframe[column].dropna()
        rows.append({
            "variable": column,
            "label": VARIABLE_LABELS[column],
            "count": int(series.count()),
            "missing": int(dataframe[column].isna().sum()),
            "mean": float(series.mean()),
            "weighted_mean": weighted_mean(dataframe[column], dataframe[WEIGHT]),
            "median": float(series.median()),
            "std": float(series.std()),
            "min": float(series.min()),
            "max": float(series.max()),
        })
    return pd.DataFrame(rows)


def categorical_summary(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Effectifs et pourcentages des variables catégorielles."""
    rows = []
    columns = [TARGET, *ORDINAL_COLUMNS, *BINARY_COLUMNS]

    for column in columns:
        values = dataframe[column].fillna(-1)
        temp = pd.DataFrame({column: values, WEIGHT: dataframe[WEIGHT]})
        counts = (
            temp.groupby(column, dropna=False)
            .agg(count=(column, "size"), weighted_count=(WEIGHT, "sum"))
            .reset_index()
        )
        counts["percentage"] = counts["count"] / counts["count"].sum() * 100
        counts["weighted_percentage"] = (
            counts["weighted_count"] / counts["weighted_count"].sum() * 100
        )

        labels = CATEGORY_LABELS.get(column, {})
        for row in counts.to_dict("records"):
            value = int(row[column])
            rows.append({
                "variable": column,
                "label": VARIABLE_LABELS[column],
                "value": value,
                "value_label": labels.get(value, str(value)),
                "count": int(row["count"]),
                "percentage": float(row["percentage"]),
                "weighted_count": float(row["weighted_count"]),
                "weighted_percentage": float(row["weighted_percentage"]),
            })

    return pd.DataFrame(rows)


def prevalence_summary(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Prévalence brute et prévalence pondérée du diabète déclaré."""
    raw_proportion = float(dataframe[TARGET].mean())
    weighted_proportion = weighted_mean(dataframe[TARGET], dataframe[WEIGHT])

    return pd.DataFrame([
        {
            "estimate": "Prévalence non pondérée",
            "proportion": raw_proportion,
            "percentage": raw_proportion * 100,
        },
        {
            "estimate": "Prévalence pondérée",
            "proportion": weighted_proportion,
            "percentage": weighted_proportion * 100,
        },
    ])


def run_descriptive(raw_dataframe, analysis_dataframe) -> dict:
    """Exécute et enregistre les analyses descriptives."""
    overview = dataset_overview(raw_dataframe, analysis_dataframe)
    continuous = continuous_summary(analysis_dataframe)
    categorical = categorical_summary(analysis_dataframe)
    prevalence = prevalence_summary(raw_dataframe)

    save_json(overview, SETTINGS.tables_dir / "dataset_overview.json")
    save_dataframe(continuous, SETTINGS.tables_dir / "continuous_summary.csv")
    save_dataframe(categorical, SETTINGS.tables_dir / "categorical_summary.csv")
    save_dataframe(prevalence, SETTINGS.tables_dir / "prevalence_summary.csv")

    return {
        "overview": overview,
        "continuous": continuous,
        "categorical": categorical,
        "prevalence": prevalence,
    }
