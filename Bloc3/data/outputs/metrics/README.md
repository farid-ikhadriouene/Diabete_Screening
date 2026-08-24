# Artefacts de métriques du Bloc 3

Les fichiers de ce dossier sont produits lors d'une même exécution du Bloc 3 sur le BRFSS 2023 nettoyé (**418 278 lignes**).

- `baseline_models.csv` : comparaison Logistic Regression / Random Forest / `GradientBoostingClassifier` sur le jeu de validation ;
- `optimized_models.csv` : résultat de `GridSearchCV(scoring="recall")` sur la Random Forest ;
- `threshold_metrics.csv` : rappel, précision, F1 et ROC-AUC pour les seuils testés sur validation ;
- `generalization_check.csv` : mêmes métriques sur train, validation et test, avec écarts par rapport au train pour contrôler la généralisation du modèle ;
- `feature_importance.csv` : importance native `feature_importances_` de la Random Forest optimisée, regroupée sur les 14 variables source ;
- `unsupervised_metrics.json` : résultats K-Means et PCA.

Les valeurs finales sont synthétisées dans `../reports/rapport_bloc3.md` et dans `../models/screening_metadata.json`.
