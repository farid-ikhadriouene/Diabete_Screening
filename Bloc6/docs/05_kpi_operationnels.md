# 05 — KPI techniques et modèles

## Données

- nombre de lignes et colonnes par zone ;
- taux de valeurs manquantes / invalides ;
- nombre de lignes rejetées par les règles de nettoyage ;
- disponibilité des datasets PROCESSED.

## Modèle de screening

- recall ;
- precision ;
- F1 ;
- ROC-AUC ;
- seuil opérationnel ;
- écart train / validation / test.

## Modèle de sentiment

- accuracy ;
- precision ;
- recall ;
- F1 ;
- ROC-AUC ;
- évolution de `loss` / `val_loss` ;
- métriques des expériences d'augmentation séparées du modèle servi.

## Serving

- état de `/health` ;
- disponibilité des artefacts ;
- succès des tests API ;
- temps de réponse ;
- taux d'erreurs HTTP ;
- disponibilité de Streamlit.

## Exploitation

Une version de production devrait centraliser ces indicateurs dans une solution d'observabilité et définir des seuils d'alerte / SLO explicites.
