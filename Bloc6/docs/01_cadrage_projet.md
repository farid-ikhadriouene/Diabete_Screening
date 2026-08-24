# 01 — Note de cadrage

## Contexte

Le projet exploite des données publiques autour du diabète pour construire deux services complémentaires :

1. un score de screening/orientation fondé sur BRFSS 2023 ;
2. une analyse de sentiment d'avis sur des médicaments liés au diabète.

L'objectif n'est pas de produire un diagnostic médical ni une recommandation thérapeutique.

## Problématique

**Comment transformer des données publiques en un pipeline reproductible permettant d'analyser des facteurs associés au diabète, d'entraîner un modèle d'orientation et de servir les résultats dans une application compréhensible ?**

Cas d'usage NLP complémentaire : **comment classer le sentiment exprimé dans des avis médicaments sans assimiler ce sentiment à une mesure d'efficacité clinique ?**

## Objectifs

- ingestion traçable des sources ;
- séparation RAW / INTERIM / PROCESSED ;
- analyses statistiques reproductibles ;
- modèle de screening évalué sur des données non vues ;
- modèle de sentiment sur texte ;
- tracking et versioning des modèles ;
- API et interface web ;
- documentation des limites, risques et règles de traitement des données.

## Périmètre

### Inclus

- BRFSS 2023 ;
- avis Drugs.com liés au diabète ;
- Docker Compose, Spark, MinIO, PostgreSQL, MLflow, FastAPI et Streamlit ;
- déploiement d'une prévisualisation publique sur Hugging Face Spaces.

### Hors périmètre

- diagnostic médical ;
- recommandation thérapeutique ;
- dossiers médicaux nominatifs ;
- prise de décision médicale automatisée ;
- SLA, haute disponibilité et exploitation clinique.

## Contraintes techniques

- Python 3.11 ;
- Java 11 ;
- Spark 3.5.7 ;
- exécution reproductible dans Docker ;
- ressources matérielles locales ;
- modèles sérialisés rechargés avec des versions compatibles.

## Critères de réussite technique

- pipeline exécutable et traçable ;
- données contrôlées avant modélisation ;
- séparation claire des jeux train / validation / test ;
- métriques enregistrées ;
- API et application testées ;
- limites d'usage visibles dans l'interface et la documentation ;
- artefacts reproductibles et versionnés.
