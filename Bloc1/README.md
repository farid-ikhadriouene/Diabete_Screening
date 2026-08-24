# Bloc 1 — Ingestion et ETL BRFSS 2023

Ce bloc collecte les sources BRFSS 2023, conserve les données brutes dans MinIO, transforme les données avec Spark puis publie un dataset exploitable dans MinIO et PostgreSQL.

## Flux

```text
CDC / BRFSS 2023 + codebook
        ↓
MinIO RAW
        ↓
Spark : sélection, nettoyage, recodage
        ↓
MinIO INTERIM → MinIO PROCESSED
                         ↓
                  PostgreSQL
                  screening_dataset
```

Les objets sont organisés sous le préfixe `brfss2023/` :

```text
raw/brfss2023/
├── archives/
├── extracted/
├── parquet/
└── metadata/

interim/brfss2023/
├── selected_dataset/
└── metadata/

processed/brfss2023/
├── screening_dataset/
└── metadata/
```

## Exécution

```powershell
docker compose up -d --build
docker compose --profile bloc1 run --rm --use-aliases bloc1-pipeline
```

Le pipeline :

1. vérifie les sources distantes et télécharge les archives si nécessaire ;
2. conserve les fichiers originaux dans RAW ;
3. convertit le XPT complet en Parquet ;
4. extrait le catalogue du codebook ;
5. sélectionne les colonnes définies dans `src/variables.py` ;
6. applique le nettoyage et le recodage Spark ;
7. produit INTERIM puis PROCESSED ;
8. génère les métadonnées de qualité ;
9. charge la table PostgreSQL `screening_dataset`.

## Sélection des variables

La sélection initiale est explicitement définie dans `src/variables.py`. Elle fixe un périmètre de 14 variables explicatives, auquel s'ajoutent la cible `DIABETE4` et le poids d'enquête `_LLCPWT`.

Cette sélection n'est pas présentée comme un sous-ensemble statistiquement optimal ni comme une validation médicale. Les blocs suivants analysent ensuite les variables retenues et leur contribution prédictive.

## Spark et Parquet

Le pipeline utilise un master Spark et deux workers. INTERIM est écrit après `repartition(8)` et PROCESSED après `coalesce(4)`.

Parquet est utilisé pour le stockage analytique intermédiaire : conservation des types, compression et lecture sélective des colonnes.

## Artefacts principaux

- `data/outputs/quality_report.json`
- `data/outputs/cleaning_rules.csv`
- `data/outputs/dataset_schema.json`
- `data/postgres_init.sql`

## Mode hors ligne

Les archives peuvent être placées manuellement dans `Bloc1/data/input/` si la source distante est indisponible.

## Interfaces locales

- MinIO : `http://localhost:9001`
- Spark Master : `http://localhost:8080`
- Spark Workers : `http://localhost:8081` et `http://localhost:8082`
- PostgreSQL : `localhost:5432`
