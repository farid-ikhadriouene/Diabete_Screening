# Bloc 2 — Analyse exploratoire et statistique

Ce bloc analyse le dataset BRFSS produit par le Bloc 1 afin de décrire la population, comparer des groupes, étudier les associations entre variables et produire des visualisations reproductibles.

## Exécution

```powershell
docker compose --profile bloc2 run --rm --use-aliases bloc2-analysis
```

## Méthodes

- statistiques descriptives pondérées et non pondérées ;
- test t de Welch pour les variables quantitatives ;
- test du Chi-deux pour les variables catégorielles ;
- corrélation de Spearman ;
- agrégations Spark ;
- visualisations Matplotlib et Plotly.

Le poids `survey_weight` est utilisé pour les estimations descriptives destinées à mieux représenter la population BRFSS. Les tests Welch, Chi-deux et Spearman restent non pondérés dans cette implémentation.

## Notebooks

- `notebooks/01_description_population.ipynb`
- `notebooks/02_tests_statistiques.ipynb`
- `notebooks/03_relations_multivariees.ipynb`
- `notebooks/04_spark_et_visualisation.ipynb`

## Sorties principales

```text
data/outputs/tables/
data/outputs/figures/
data/outputs/reports/rapport_analyse.md
```

Les analyses montrent des associations statistiques ; elles ne sont pas interprétées comme des relations causales.
