# 02 — Cahier des charges

## Besoins fonctionnels

| ID | Besoin | Critère d'acceptation |
|---|---|---|
| F01 | Ingestion BRFSS | archive, extraction et données RAW traçables |
| F02 | Data Lake | zones `raw`, `interim`, `processed` documentées |
| F03 | Nettoyage | dataset PROCESSED conforme au schéma et règles enregistrées |
| F04 | Statistiques | analyses descriptives, inférentielles et visualisations |
| F05 | ML supervisé | pipeline sklearn sauvegardé et métriques produites |
| F06 | ML non supervisé | segmentation K-Means et visualisation PCA |
| F07 | NLP/DL | modèle de sentiment utilisant le texte de l'avis |
| F08 | Évaluation DL | métriques validation/test et limites documentées |
| F09 | Tracking modèles | modèles et métadonnées enregistrés dans MLflow |
| F10 | API | endpoints health, modèles, screening, sentiment et reviews |
| F11 | Application | interface Streamlit avec screening, sentiment et synthèse reviews |
| F12 | Déploiement | package Docker autonome pour Hugging Face Space |

## Exigences non fonctionnelles

- **Reproductibilité** : démarrage local par Docker Compose ;
- **Traçabilité** : artefacts et métriques stockés à des chemins stables ;
- **Sécurité** : secrets hors Git, validation Pydantic des entrées ;
- **Portabilité** : versions runtime figées ;
- **Maintenabilité** : séparation entre données, entraînement, serving et interface ;
- **Explicabilité** : limites et nature non diagnostique du score visibles ;
- **Robustesse** : erreurs explicites lorsque les artefacts requis sont absents.

## Architecture

```text
Sources publiques
      ↓
MinIO RAW → INTERIM → PROCESSED
      ↓
Statistiques / ML / DL
      ↓
Artefacts modèles
      ├──────────────→ MLflow Tracking / Registry
      └──────────────→ FastAPI → Streamlit
```

MLflow n'est pas une dépendance runtime du serving : l'API charge les artefacts validés localement.

## Données

### BRFSS

- cible : diabète déclaré ;
- poids d'enquête utilisé pour certaines statistiques ;
- poids d'enquête exclu des features du modèle ;
- cible exclue des features.

### Avis médicaments

- texte comme feature principale ;
- rating utilisé uniquement pour construire le label sentiment ;
- sentiment distinct de l'efficacité clinique.
