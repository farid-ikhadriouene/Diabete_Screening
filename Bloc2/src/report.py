"""Génération du rapport synthétique du Bloc 2."""

from pathlib import Path

from config import SETTINGS


def build_report(descriptive, inferential, multivariate, spark_metrics) -> Path:
    raw_prevalence = descriptive["prevalence"].iloc[0]["percentage"]
    weighted_prevalence = descriptive["prevalence"].iloc[1]["percentage"]

    def format_pvalue(value: float) -> str:
        return "p < 0,001" if value < 0.001 else f"p = {value:.3f}"

    continuous_lines = []
    for row in inferential["continuous"].itertuples():
        continuous_lines.append(
            f"- {row.label} : moyenne sans diabète déclaré = "
            f"{row.mean_without_reported_diagnosis:.2f}, moyenne avec diabète déclaré = "
            f"{row.mean_with_reported_diagnosis:.2f}, {format_pvalue(row.p_value)}."
        )

    categorical = inferential["categorical"].sort_values("p_value").head(5)
    categorical_lines = [
        f"- {row.label} : Chi-deux, {format_pvalue(row.p_value)}."
        for row in categorical.itertuples()
    ]

    strongest = multivariate["strongest"].head(5)
    correlation_lines = [
        f"- {row.label_1} / {row.label_2} : rho = {row.correlation:.3f}."
        for row in strongest.itertuples()
    ]

    content = f"""# Rapport d'analyse du Bloc 2

## Objectif

Décrire les répondants BRFSS 2023, comparer simplement les profils avec et sans diabète déclaré, étudier les relations entre plusieurs variables, puis reproduire des agrégations avec Spark. Ces résultats servent à comprendre les données avant la modélisation du Bloc 3.

## Données analysées

- Nombre de lignes : {descriptive['overview']['rows']:,}
- Nombre de colonnes : {descriptive['overview']['columns']}
- Prévalence non pondérée : {raw_prevalence:.2f}%
- Prévalence pondérée : {weighted_prevalence:.2f}%

## Analyse descriptive

Les variables numériques sont résumées avec la moyenne, la moyenne pondérée, la médiane et l'écart-type. Les variables catégorielles sont décrites avec des effectifs et des pourcentages.

## Tests statistiques simples

Pour les variables numériques, le test t de Welch compare les moyennes des deux groupes. Pour les variables catégorielles, le test du Chi-deux recherche une association avec le diabète déclaré.

### Variables numériques

{chr(10).join(continuous_lines) if continuous_lines else '- Aucun résultat disponible.'}

### Variables catégorielles

{chr(10).join(categorical_lines) if categorical_lines else '- Aucun résultat disponible.'}

Une p-value inférieure à 0,05 signale une différence ou une association statistiquement significative dans cette analyse. Elle ne mesure pas une causalité et ne remplace pas l'interprétation métier.

## Relations entre plusieurs variables

Une matrice de corrélation de Spearman permet de visualiser les relations entre plusieurs variables numériques ou ordinales.

{chr(10).join(correlation_lines) if correlation_lines else '- Aucune corrélation supérieure au seuil retenu.'}

## Traitement distribué avec Spark

- Version Spark : {spark_metrics['spark_version']}
- Master : {spark_metrics['spark_master']}
- Nombre de lignes : {spark_metrics['rows']:,}
- Partitions : {spark_metrics['partitions']}
- Durée de l'étape Spark : {spark_metrics['duration_seconds']} secondes

Spark réalise des comptages et des agrégations sur le cluster Docker. Sur ce volume de données, Pandas pourrait suffire sur une seule machine ; Spark est conservé pour disposer d'un pipeline capable de répartir le calcul et de monter en charge.

## Visualisations

Le Bloc 2 produit des graphiques simples : prévalence, distribution de l'IMC, boxplot de l'IMC selon la cible, matrice de corrélation de Spearman et graphique Plotly interactif.

## Implications pour le projet et recommandations de restitution

- **Communiquer la prévalence pondérée ({weighted_prevalence:.2f}%)** pour décrire la population, tout en conservant la prévalence non pondérée ({raw_prevalence:.2f}%) pour documenter le jeu effectivement modélisé. Les deux valeurs répondent à des usages différents et ne doivent pas être confondues.
- **Prioriser l'explicabilité des variables associées au diabète déclaré**, notamment l'IMC, la santé physique, l'âge, l'état de santé général et l'hypertension, lors du Bloc 3. Ces associations servent à orienter l'analyse des features mais ne prouvent pas de causalité.
- **Évaluer les performances du modèle par sous-groupes** (par exemple tranches d'âge et niveaux d'état de santé) avant toute interprétation opérationnelle, afin de vérifier qu'un score global ne masque pas des écarts importants.
- **Présenter le résultat final comme un outil d'orientation vers un dépistage**, et non comme un diagnostic médical ou une recommandation thérapeutique.

## Limites

- L'enquête est transversale et déclarative.
- La cible correspond à un diabète déjà déclaré, pas à un diagnostic réalisé par l'application.
- Les poids d'enquête sont utilisés pour la description pondérée, mais les tests statistiques restent volontairement simples.
- Une association statistique ne démontre pas une relation de cause à effet.
"""

    path = SETTINGS.reports_dir / "rapport_analyse.md"
    path.write_text(content, encoding="utf-8")
    return path
