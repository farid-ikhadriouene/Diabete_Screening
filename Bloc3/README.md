# Bloc 3 — Machine Learning structuré

Ce bloc entraîne et évalue un modèle de screening à partir du dataset BRFSS préparé en amont. Il contient également une segmentation exploratoire non supervisée.

## Exécution

```powershell
docker compose --profile bloc3 run --rm --use-aliases bloc3-training
```

## Pipeline supervisé

1. séparation train / validation / test ;
2. preprocessing avec `ColumnTransformer` ;
3. comparaison de Régression Logistique, Random Forest et Gradient Boosting ;
4. optimisation de la Random Forest avec `GridSearchCV` ;
5. choix du seuil sur le jeu de validation ;
6. évaluation finale sur le test ;
7. contrôle de généralisation train / validation / test ;
8. export du pipeline complet.

Le seuil opérationnel actuel est `0.47`. Le choix privilégie le recall pour un usage de screening, au prix d'une précision plus faible.

## Segmentation

K-Means est évalué pour plusieurs valeurs de `k` avec le score de silhouette. PCA est utilisé uniquement pour la visualisation en deux dimensions. Les clusters sont exploratoires et ne sont pas des catégories cliniques.

## Artefacts servis

```text
data/outputs/models/screening_pipeline.joblib
data/outputs/models/screening_metadata.json
```

## Métriques et rapports

```text
data/outputs/metrics/baseline_models.csv
data/outputs/metrics/optimized_models.csv
data/outputs/metrics/generalization_check.csv
data/outputs/metrics/feature_importance.csv
data/outputs/metrics/unsupervised_metrics.json
data/outputs/reports/rapport_bloc3.md
```

Le modèle sert à l'orientation vers un dépistage ; il ne remplace pas un diagnostic médical.
