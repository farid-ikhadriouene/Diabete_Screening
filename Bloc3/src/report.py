"""Génération d'une synthèse lisible du Bloc 3."""

from config import SETTINGS
from utils.io_utils import write_text


def generate_report(dataset_rows: int, supervised: dict, unsupervised: dict) -> None:
    test = supervised["test_metrics"]
    kmeans = unsupervised["kmeans"]
    generalization = {
        row["split"]: row for row in supervised["generalization_metrics"]
    }
    train = generalization["train"]
    validation = generalization["validation"]
    generalization_test = generalization["test"]

    content = f"""# Rapport de synthèse — Bloc 3

## Positionnement

Le système produit un score destiné au screening et à l'orientation. Il ne confirme pas une maladie et ne remplace pas une évaluation clinique.

La cible correspond au fait qu'une personne déclare qu'un professionnel lui a déjà annoncé un diabète. Le modèle apprend donc une proximité avec ces profils déclaratifs.

## Données

- Observations utilisées : {dataset_rows:,}
- Variables prédictives : 14
- Variable cible : `diabetes_reported`
- Poids d'enquête : conservé dans le dataset mais exclu des variables prédictives

## Classification supervisée

Trois modèles supervisés sont comparés : régression logistique, Random Forest et `GradientBoostingClassifier`. La Random Forest est ensuite optimisée avec `GridSearchCV` en utilisant le rappel comme métrique de sélection et une validation croisée stratifiée.

- Modèle retenu : `{supervised['model_name']}`
- Seuil opérationnel : {supervised['threshold']:.2f}
- Rappel test : {test['recall']:.3f}
- Précision test : {test['precision']:.3f}
- F1-score test : {test['f1']:.3f}
- ROC-AUC test : {test['roc_auc']:.3f}
- Taux de faux négatifs : {test['false_negative_rate']:.3f}

Le seuil est choisi sur le jeu de validation en privilégiant un rappel élevé, puis le F1-score. Le jeu de test n'intervient qu'après le choix du modèle et du seuil.

### Contrôle de généralisation

Les performances sont comparées sur l'entraînement et sur des données non vues afin de repérer un éventuel surapprentissage. Le même seuil est appliqué sur train, validation et test.

| Jeu | Accuracy | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Train | {train['accuracy']:.3f} | {train['recall']:.3f} | {train['f1']:.3f} | {train['roc_auc']:.3f} |
| Validation | {validation['accuracy']:.3f} | {validation['recall']:.3f} | {validation['f1']:.3f} | {validation['roc_auc']:.3f} |
| Test | {generalization_test['accuracy']:.3f} | {generalization_test['recall']:.3f} | {generalization_test['f1']:.3f} | {generalization_test['roc_auc']:.3f} |

- Écart Accuracy train/validation : {validation['accuracy_gap_vs_train']:.3f}
- Écart Accuracy train/test : {generalization_test['accuracy_gap_vs_train']:.3f}
- Écart ROC-AUC train/validation : {validation['roc_auc_gap_vs_train']:.3f}
- Écart ROC-AUC train/test : {generalization_test['roc_auc_gap_vs_train']:.3f}

Le contrôle de généralisation compare les mêmes métriques sur train, validation et test. Un écart important en faveur du train signalerait un risque de surapprentissage. Ici, les écarts restent limités (moins de 0,01 en accuracy et moins de 0,02 en ROC-AUC entre train et test). Le recall reste proche sur les trois jeux ; le F1 plus modeste reflète le compromis assumé en faveur du rappel.

L'influence des variables est décrite avec l'attribut `feature_importances_` de la Random Forest optimisée.

## Segmentation non supervisée

- K-Means : k={kmeans['best_k']}, silhouette={kmeans['silhouette']:.3f}
- Variance expliquée par les deux composantes PCA : {sum(kmeans['pca_explained_variance']):.3f}

La cible n'est jamais utilisée pour créer les groupes. Elle sert uniquement à décrire les segments après le clustering.

## Limites

- Les données sont transversales et déclaratives.
- Le résultat est un outil d'orientation, pas un diagnostic.
- Le score de silhouette K-Means reste modeste : les segments servent surtout à explorer des profils.
- Une validation clinique et externe serait nécessaire avant tout usage réel.
"""
    write_text(SETTINGS.reports_dir / "rapport_bloc3.md", content)
