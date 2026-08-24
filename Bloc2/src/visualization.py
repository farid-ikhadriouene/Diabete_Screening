"""Visualisations simples du Bloc 2 avec Matplotlib et Plotly."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from config import CATEGORY_LABELS, SETTINGS, TARGET, VARIABLE_LABELS


def _sample(dataframe: pd.DataFrame) -> pd.DataFrame:
    if len(dataframe) <= SETTINGS.plot_sample_size:
        return dataframe
    return dataframe.sample(
        SETTINGS.plot_sample_size,
        random_state=SETTINGS.random_seed,
    )


def plot_prevalence(prevalence: pd.DataFrame) -> None:
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.bar(prevalence["estimate"], prevalence["percentage"])
    axis.set_ylabel("Pourcentage")
    axis.set_title("Prévalence du diabète déclaré")
    axis.tick_params(axis="x", rotation=15)

    for index, value in enumerate(prevalence["percentage"]):
        axis.text(index, value + 0.3, f"{value:.2f}%", ha="center")

    figure.tight_layout()
    figure.savefig(SETTINGS.figures_dir / "01_prevalence.png", dpi=150)
    plt.close(figure)


def plot_bmi_distribution(dataframe: pd.DataFrame) -> None:
    sample = _sample(dataframe)
    values = sample["bmi"].dropna()

    figure, axis = plt.subplots(figsize=(9, 5))
    axis.hist(values, bins=30, edgecolor="black")
    axis.axvline(values.median(), linestyle="--", linewidth=1.5, label="Médiane")
    axis.set_title("Distribution de l'indice de masse corporelle")
    axis.set_xlabel("IMC")
    axis.set_ylabel("Nombre de répondants")
    axis.legend()

    figure.tight_layout()
    figure.savefig(SETTINGS.figures_dir / "02_distribution_bmi.png", dpi=150)
    plt.close(figure)


def plot_bmi_boxplot(dataframe: pd.DataFrame) -> None:
    sample = _sample(dataframe)
    groups = [
        sample.loc[sample[TARGET] == value, "bmi"].dropna()
        for value in [0, 1]
    ]

    figure, axis = plt.subplots(figsize=(8, 5))
    axis.boxplot(
        groups,
        labels=[CATEGORY_LABELS[TARGET][0], CATEGORY_LABELS[TARGET][1]],
        showfliers=False,
    )
    axis.set_title("IMC selon le diabète déclaré")
    axis.set_ylabel("IMC")

    figure.tight_layout()
    figure.savefig(SETTINGS.figures_dir / "03_boxplot_bmi.png", dpi=150)
    plt.close(figure)


def plot_correlation_heatmap(spearman: pd.DataFrame) -> None:
    labels = [VARIABLE_LABELS.get(column, column) for column in spearman.columns]
    values = spearman.to_numpy(dtype=float)

    figure, axis = plt.subplots(figsize=(13, 10))
    image = axis.imshow(values, vmin=-1, vmax=1, aspect="auto")
    axis.set_xticks(np.arange(len(labels)), labels=labels, rotation=90)
    axis.set_yticks(np.arange(len(labels)), labels=labels)
    axis.set_title("Matrice de corrélation de Spearman")
    figure.colorbar(image, ax=axis, label="Corrélation")

    figure.tight_layout()
    figure.savefig(SETTINGS.figures_dir / "04_correlation_spearman.png", dpi=150)
    plt.close(figure)


def build_interactive_prevalence(prevalence: pd.DataFrame) -> None:
    figure = go.Figure(
        data=[
            go.Bar(
                x=prevalence["estimate"],
                y=prevalence["percentage"],
                text=[f"{value:.2f}%" for value in prevalence["percentage"]],
                textposition="outside",
            )
        ]
    )
    figure.update_layout(
        title="Prévalence du diabète déclaré - BRFSS 2023",
        yaxis_title="Pourcentage",
        xaxis_title="Estimation",
    )
    figure.write_html(
        SETTINGS.figures_dir / "05_prevalence_interactive.html",
        include_plotlyjs=True,
    )


def run_visualizations(dataframe, descriptive, multivariate) -> None:
    plot_prevalence(descriptive["prevalence"])
    plot_bmi_distribution(dataframe)
    plot_bmi_boxplot(dataframe)
    plot_correlation_heatmap(multivariate["spearman"])
    build_interactive_prevalence(descriptive["prevalence"])
