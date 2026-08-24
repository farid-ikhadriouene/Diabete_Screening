"""Segmentation K-Means et visualisation PCA."""

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from config import FEATURES, SETTINGS, TARGET
from src.preprocessing import build_preprocessor
from utils.io_utils import write_json


def _sample(dataframe: pd.DataFrame, maximum: int) -> pd.DataFrame:
    if len(dataframe) <= maximum:
        return dataframe.copy()
    return dataframe.sample(maximum, random_state=SETTINGS.random_seed).copy()


def run_kmeans(dataframe: pd.DataFrame) -> dict:
    sample = _sample(dataframe, SETTINGS.cluster_sample_size)
    preprocessor = build_preprocessor()
    matrix = preprocessor.fit_transform(sample[FEATURES])

    rows = []
    models = {}
    for k in range(SETTINGS.kmeans_min_k, SETTINGS.kmeans_max_k + 1):
        model = KMeans(
            n_clusters=k,
            init="k-means++",
            n_init=20,
            random_state=SETTINGS.random_seed,
        )
        labels = model.fit_predict(matrix)
        silhouette = silhouette_score(
            matrix,
            labels,
            sample_size=min(SETTINGS.silhouette_sample_size, len(sample)),
            random_state=SETTINGS.random_seed,
        )
        rows.append({"k": k, "inertia": model.inertia_, "silhouette": silhouette})
        models[k] = model

    scores = pd.DataFrame(rows)
    best_k = int(scores.sort_values("silhouette", ascending=False).iloc[0]["k"])
    best_model = models[best_k]
    labels = best_model.predict(matrix)

    pca = PCA(n_components=2, random_state=SETTINGS.random_seed)
    coordinates = pca.fit_transform(matrix)

    assignments = sample.reset_index(drop=True).copy()
    assignments["cluster_kmeans"] = labels
    assignments["pca_1"] = coordinates[:, 0]
    assignments["pca_2"] = coordinates[:, 1]

    profiles = (
        assignments.groupby("cluster_kmeans")[[*FEATURES, TARGET]]
        .mean()
        .reset_index()
    )
    counts = assignments["cluster_kmeans"].value_counts().sort_index()
    profiles.insert(1, "observations", profiles["cluster_kmeans"].map(counts))

    SETTINGS.clusters_dir.mkdir(parents=True, exist_ok=True)
    SETTINGS.models_dir.mkdir(parents=True, exist_ok=True)
    SETTINGS.figures_dir.mkdir(parents=True, exist_ok=True)

    scores.to_csv(SETTINGS.clusters_dir / "kmeans_scores.csv", index=False)
    profiles.to_csv(SETTINGS.clusters_dir / "kmeans_profiles.csv", index=False)
    assignments.head(5000).to_csv(
        SETTINGS.clusters_dir / "kmeans_assignments_sample.csv", index=False
    )
    joblib.dump(
        {"preprocessor": preprocessor, "kmeans": best_model, "pca": pca},
        SETTINGS.models_dir / "segmentation_kmeans.joblib",
    )

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(scores["k"], scores["inertia"], marker="o")
    ax.set_xlabel("Nombre de clusters k")
    ax.set_ylabel("Inertie")
    ax.set_title("Méthode du coude")
    fig.tight_layout()
    fig.savefig(SETTINGS.figures_dir / "kmeans_elbow.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(scores["k"], scores["silhouette"], marker="o")
    ax.axvline(best_k, linestyle="--", label=f"k retenu : {best_k}")
    ax.set_xlabel("Nombre de clusters k")
    ax.set_ylabel("Score de silhouette")
    ax.set_title("Choix du nombre de clusters")
    ax.legend()
    fig.tight_layout()
    fig.savefig(SETTINGS.figures_dir / "kmeans_silhouette.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(
        assignments["pca_1"],
        assignments["pca_2"],
        c=assignments["cluster_kmeans"],
        s=10,
        alpha=0.55,
    )
    ax.set_xlabel("Composante principale 1")
    ax.set_ylabel("Composante principale 2")
    ax.set_title("Segments K-Means projetés par PCA")
    fig.colorbar(scatter, ax=ax, label="Cluster")
    fig.tight_layout()
    fig.savefig(SETTINGS.figures_dir / "kmeans_pca.png", dpi=160)
    plt.close(fig)

    return {
        "sample_rows": len(sample),
        "best_k": best_k,
        "silhouette": float(scores.loc[scores["k"] == best_k, "silhouette"].iloc[0]),
        "pca_explained_variance": pca.explained_variance_ratio_.tolist(),
        "target_excluded_from_clustering": True,
    }


def run_unsupervised(dataframe: pd.DataFrame) -> dict:
    result = {"kmeans": run_kmeans(dataframe)}
    SETTINGS.metrics_dir.mkdir(parents=True, exist_ok=True)
    write_json(SETTINGS.metrics_dir / "unsupervised_metrics.json", result)
    return result
