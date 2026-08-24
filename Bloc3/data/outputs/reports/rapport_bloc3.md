# Rapport de synthèse — Bloc 3

## Positionnement

Le système produit un score destiné au screening et à l'orientation. Il ne confirme pas une maladie et ne remplace pas une évaluation clinique.

La cible correspond au fait qu'une personne déclare qu'un professionnel lui a déjà annoncé un diabète. Le modèle apprend donc une proximité avec ces profils déclaratifs.

## Données

- Observations utilisées : 418,278
- Variables prédictives : 14
- Variable cible : `diabetes_reported`
- Poids d'enquête : conservé dans le dataset mais exclu des variables prédictives

## Classification supervisée

Trois modèles supervisés sont comparés : régression logistique, Random Forest et `GradientBoostingClassifier`. La Random Forest est ensuite optimisée avec `GridSearchCV` en utilisant le rappel comme métrique de sélection et une validation croisée stratifiée.

- Modèle retenu : `random_forest_optimized`
- Seuil opérationnel : 0.48
- Rappel test : 0.802
- Précision test : 0.299
- F1-score test : 0.436
- ROC-AUC test : 0.819
- Taux de faux négatifs : 0.198

Le seuil est choisi sur le jeu de validation en privilégiant un rappel élevé, puis le F1-score. Le jeu de test n'intervient qu'après le choix du modèle et du seuil.

### Contrôle de généralisation

Les performances sont comparées sur l'entraînement et sur des données non vues afin de repérer un éventuel surapprentissage. Le même seuil est appliqué sur train, validation et test.

| Jeu | Accuracy | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Train | 0.710 | 0.832 | 0.450 | 0.837 |
| Validation | 0.703 | 0.808 | 0.438 | 0.821 |
| Test | 0.704 | 0.802 | 0.436 | 0.819 |

- Écart Accuracy train/validation : 0.007
- Écart Accuracy train/test : 0.006
- Écart ROC-AUC train/validation : 0.015
- Écart ROC-AUC train/test : 0.018

Le contrôle de généralisation compare les mêmes métriques sur train, validation et test. Un écart important en faveur du train signalerait un risque de surapprentissage. Ici, les écarts restent limités (moins de 0,01 en accuracy et moins de 0,02 en ROC-AUC entre train et test). Le recall reste proche sur les trois jeux ; le F1 plus modeste reflète le compromis assumé en faveur du rappel.

L'influence des variables est décrite avec l'attribut `feature_importances_` de la Random Forest optimisée.

## Segmentation non supervisée

- K-Means : k=2, silhouette=0.223
- Variance expliquée par les deux composantes PCA : 0.379

La cible n'est jamais utilisée pour créer les groupes. Elle sert uniquement à décrire les segments après le clustering.

## Limites

- Les données sont transversales et déclaratives.
- Le résultat est un outil d'orientation, pas un diagnostic.
- Le score de silhouette K-Means reste modeste : les segments servent surtout à explorer des profils.
- Une validation clinique et externe serait nécessaire avant tout usage réel.
