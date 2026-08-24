"""Classification supervisée, optimisation et interprétation."""

from dataclasses import dataclass
from pathlib import Path
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from config import FEATURE_LABELS, FEATURES, SETTINGS, TARGET
from src.preprocessing import build_preprocessor
from utils.io_utils import write_json
from utils.metrics import classification_metrics, select_operational_threshold, threshold_table


@dataclass
class DataSplits:
    X_train: pd.DataFrame
    X_validation: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_validation: pd.Series
    y_test: pd.Series


def split_dataset(dataframe: pd.DataFrame) -> DataSplits:
    """Sépare les données en train, validation et test de façon stratifiée."""
    X = dataframe[FEATURES].copy()
    y = dataframe[TARGET].astype(int)

    X_train_validation, X_test, y_train_validation, y_test = train_test_split(
        X,
        y,
        test_size=SETTINGS.test_size,
        random_state=SETTINGS.random_seed,
        stratify=y,
    )
    X_train, X_validation, y_train, y_validation = train_test_split(
        X_train_validation,
        y_train_validation,
        test_size=SETTINGS.validation_size,
        random_state=SETTINGS.random_seed,
        stratify=y_train_validation,
    )
    return DataSplits(
        X_train, X_validation, X_test, y_train, y_validation, y_test
    )


def _pipeline(classifier) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", classifier),
        ]
    )


def build_baseline_models() -> dict[str, Pipeline]:
    """Trois modèles supervisés directement présents dans le corpus."""
    seed = SETTINGS.random_seed
    return {
        "logistic_regression": _pipeline(
            LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=seed,
            )
        ),
        "random_forest": _pipeline(
            RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced",
                max_depth=16,
                min_samples_leaf=3,
                n_jobs=-1,
                random_state=seed,
            )
        ),
        "gradient_boosting": _pipeline(
            GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.05,
                max_depth=2,
                random_state=seed,
            )
        ),
    }


def _score_model(name: str, model: Pipeline, splits: DataSplits) -> tuple[dict, Pipeline]:
    started = time.perf_counter()
    model.fit(splits.X_train, splits.y_train)
    duration = time.perf_counter() - started
    probabilities = model.predict_proba(splits.X_validation)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    metrics = classification_metrics(splits.y_validation, predictions, probabilities)
    return {"model": name, "fit_seconds": duration, **metrics}, model


def compare_baselines(splits: DataSplits) -> tuple[pd.DataFrame, dict[str, Pipeline]]:
    rows = []
    fitted = {}
    for name, model in build_baseline_models().items():
        result, trained = _score_model(name, model, splits)
        rows.append(result)
        fitted[name] = trained
    return pd.DataFrame(rows).sort_values(["recall", "f1"], ascending=False), fitted


def _sample_for_tuning(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    maximum = min(SETTINGS.tuning_sample_size, len(X))
    if maximum == len(X):
        return X, y
    X_sample, _, y_sample, _ = train_test_split(
        X,
        y,
        train_size=maximum,
        random_state=SETTINGS.random_seed,
        stratify=y,
    )
    return X_sample, y_sample


def tune_random_forest(splits: DataSplits) -> tuple[pd.DataFrame, Pipeline]:
    """Recherche courte de paramètres sur la Random Forest avec le recall."""
    X_tune, y_tune = _sample_for_tuning(splits.X_train, splits.y_train)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SETTINGS.random_seed)

    pipeline = _pipeline(
        RandomForestClassifier(
            class_weight="balanced",
            n_jobs=-1,
            random_state=SETTINGS.random_seed,
        )
    )
    grid = {
        "classifier__n_estimators": [150, 250],
        "classifier__max_depth": [10, None],
        "classifier__min_samples_leaf": [1, 5],
    }

    search = GridSearchCV(
        pipeline,
        param_grid=grid,
        scoring="recall",
        cv=cv,
        n_jobs=-1,
        refit=True,
        verbose=1,
    )
    started = time.perf_counter()
    search.fit(X_tune, y_tune)
    tuning_seconds = time.perf_counter() - started

    model = search.best_estimator_
    model.fit(splits.X_train, splits.y_train)
    probabilities = model.predict_proba(splits.X_validation)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    metrics = classification_metrics(splits.y_validation, predictions, probabilities)

    table = pd.DataFrame([
        {
            "model": "random_forest_optimized",
            "tuning_seconds": tuning_seconds,
            "best_cv_recall": search.best_score_,
            "best_params": str(search.best_params_),
            **metrics,
        }
    ])
    return table, model


def choose_model(
    baseline_table: pd.DataFrame,
    baseline_models: dict[str, Pipeline],
    optimized_table: pd.DataFrame,
    optimized_model: Pipeline,
) -> tuple[str, Pipeline]:
    """Privilégie le recall, puis le F1 et enfin le ROC-AUC sur validation."""
    comparison = pd.concat(
        [
            baseline_table[["model", "recall", "f1", "roc_auc"]],
            optimized_table[["model", "recall", "f1", "roc_auc"]],
        ],
        ignore_index=True,
    )
    eligible = comparison[comparison["recall"] >= SETTINGS.target_recall]
    ranking = eligible if not eligible.empty else comparison
    selected_name = ranking.sort_values(
        ["recall", "f1", "roc_auc"], ascending=False
    ).iloc[0]["model"]

    if selected_name == "random_forest_optimized":
        return selected_name, optimized_model
    return selected_name, baseline_models[selected_name]


def optimize_threshold(model: Pipeline, splits: DataSplits) -> tuple[float, pd.DataFrame, dict]:
    probabilities = model.predict_proba(splits.X_validation)[:, 1]
    table = threshold_table(
        splits.y_validation,
        probabilities,
        np.round(np.arange(0.05, 0.951, 0.01), 2),
    )
    selected = select_operational_threshold(table, SETTINGS.target_recall)
    return float(selected["threshold"]), table, selected.to_dict()


def evaluate_test(model: Pipeline, splits: DataSplits, threshold: float) -> dict:
    probabilities = model.predict_proba(splits.X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    return classification_metrics(splits.y_test, predictions, probabilities)


def evaluate_generalization(
    model: Pipeline, splits: DataSplits, threshold: float
) -> pd.DataFrame:
    """Compare les mêmes métriques sur train, validation et test.

    Un écart important en faveur du train signale un risque de surapprentissage.
    """
    datasets = [
        ("train", splits.X_train, splits.y_train),
        ("validation", splits.X_validation, splits.y_validation),
        ("test", splits.X_test, splits.y_test),
    ]
    rows = []
    for split_name, X_split, y_split in datasets:
        probabilities = model.predict_proba(X_split)[:, 1]
        predictions = (probabilities >= threshold).astype(int)
        metrics = classification_metrics(y_split, predictions, probabilities)
        rows.append({"split": split_name, "rows": len(X_split), **metrics})

    table = pd.DataFrame(rows)
    train_row = table.loc[table["split"] == "train"].iloc[0]
    for metric in ("accuracy", "recall", "f1", "roc_auc"):
        table[f"{metric}_gap_vs_train"] = train_row[metric] - table[metric]
    return table


def _source_feature_name(transformed_name: str) -> str | None:
    """Ramène le nom d'une colonne transformée vers la variable BRFSS source."""
    clean_name = transformed_name.split("__", 1)[-1]
    for feature in FEATURES:
        if clean_name == feature or clean_name.startswith(f"{feature}_"):
            return feature
    return None


def compute_feature_importance(random_forest_model: Pipeline) -> pd.DataFrame:
    """Utilise feature_importances_ de la Random Forest, comme dans le corpus."""
    preprocessor = random_forest_model.named_steps["preprocessor"]
    classifier = random_forest_model.named_steps["classifier"]
    transformed_names = preprocessor.get_feature_names_out()
    importances = classifier.feature_importances_

    rows = []
    for transformed_name, importance in zip(transformed_names, importances):
        source_feature = _source_feature_name(str(transformed_name))
        if source_feature is not None:
            rows.append({"feature": source_feature, "importance": float(importance)})

    table = pd.DataFrame(rows)
    aggregated = (
        table.groupby("feature", as_index=False)["importance"]
        .sum()
        .rename(columns={"importance": "importance_mean"})
    )
    aggregated["label"] = aggregated["feature"].map(FEATURE_LABELS)
    return aggregated[["feature", "label", "importance_mean"]].sort_values(
        "importance_mean", ascending=False
    )


def save_supervised_figures(
    model: Pipeline,
    splits: DataSplits,
    threshold: float,
    threshold_data: pd.DataFrame,
    generalization_data: pd.DataFrame,
    importance: pd.DataFrame,
    figures_dir: Path,
) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    probabilities = model.predict_proba(splits.X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        splits.y_test, predictions, display_labels=["Non déclaré", "Déclaré"], ax=ax
    )
    ax.set_title(f"Matrice de confusion — seuil {threshold:.2f}")
    fig.tight_layout()
    fig.savefig(figures_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    PrecisionRecallDisplay.from_predictions(splits.y_test, probabilities, ax=ax)
    ax.set_title("Courbe précision-rappel")
    fig.tight_layout()
    fig.savefig(figures_dir / "precision_recall_curve.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    RocCurveDisplay.from_predictions(splits.y_test, probabilities, ax=ax)
    ax.set_title("Courbe ROC")
    fig.tight_layout()
    fig.savefig(figures_dir / "roc_curve.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(threshold_data["threshold"], threshold_data["recall"], label="Rappel")
    ax.plot(threshold_data["threshold"], threshold_data["precision"], label="Précision")
    ax.plot(threshold_data["threshold"], threshold_data["f1"], label="F1-score")
    ax.axvline(threshold, linestyle="--", label=f"Seuil retenu : {threshold:.2f}")
    ax.set_xlabel("Seuil")
    ax.set_ylabel("Score")
    ax.set_title("Choix du seuil d'orientation")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "threshold_optimization.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    x_labels = generalization_data["split"].tolist()
    for metric, label in (
        ("accuracy", "Accuracy"),
        ("recall", "Rappel"),
        ("f1", "F1-score"),
        ("roc_auc", "ROC-AUC"),
    ):
        ax.plot(x_labels, generalization_data[metric], marker="o", label=label)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Contrôle de généralisation — train / validation / test")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "generalization_scores.png", dpi=160)
    plt.close(fig)

    top = importance.head(14).sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top["label"], top["importance_mean"])
    ax.set_xlabel("Importance native Random Forest")
    ax.set_title("Influence des variables — Random Forest")
    fig.tight_layout()
    fig.savefig(figures_dir / "feature_importance.png", dpi=160)
    plt.close(fig)


def run_supervised(dataframe: pd.DataFrame) -> dict:
    splits = split_dataset(dataframe)
    baseline_table, baseline_models = compare_baselines(splits)
    optimized_table, optimized_model = tune_random_forest(splits)
    selected_name, selected_model = choose_model(
        baseline_table, baseline_models, optimized_table, optimized_model
    )

    threshold, threshold_data, threshold_summary = optimize_threshold(selected_model, splits)
    test_metrics = evaluate_test(selected_model, splits, threshold)
    generalization_data = evaluate_generalization(selected_model, splits, threshold)
    importance = compute_feature_importance(optimized_model)

    SETTINGS.metrics_dir.mkdir(parents=True, exist_ok=True)
    SETTINGS.models_dir.mkdir(parents=True, exist_ok=True)
    baseline_table.to_csv(SETTINGS.metrics_dir / "baseline_models.csv", index=False)
    optimized_table.to_csv(SETTINGS.metrics_dir / "optimized_models.csv", index=False)
    threshold_data.to_csv(SETTINGS.metrics_dir / "threshold_metrics.csv", index=False)
    generalization_data.to_csv(
        SETTINGS.metrics_dir / "generalization_check.csv", index=False
    )
    importance.to_csv(SETTINGS.metrics_dir / "feature_importance.csv", index=False)

    joblib.dump(selected_model, SETTINGS.models_dir / "screening_pipeline.joblib")
    metadata = {
        "model_name": selected_name,
        "features": FEATURES,
        "target": TARGET,
        "threshold": threshold,
        "target_recall": SETTINGS.target_recall,
        "validation_threshold_metrics": threshold_summary,
        "test_metrics": test_metrics,
        "generalization_metrics": generalization_data.to_dict(orient="records"),
        "train_rows": len(splits.X_train),
        "validation_rows": len(splits.X_validation),
        "test_rows": len(splits.X_test),
        "feature_importance_model": "random_forest_optimized",
        "random_forest_best_params": optimized_table.iloc[0]["best_params"],
        "usage": "Screening et orientation, sans diagnostic.",
    }
    write_json(SETTINGS.models_dir / "screening_metadata.json", metadata)
    save_supervised_figures(
        selected_model,
        splits,
        threshold,
        threshold_data,
        generalization_data,
        importance,
        SETTINGS.figures_dir,
    )
    return metadata
