# Diabetes Data Science Platform

Plateforme Data Science consacrée au **screening du risque de diabète** à partir de BRFSS 2023 et à **l'analyse de sentiment d'avis sur des médicaments liés au diabète**.

Le dépôt conserve une organisation en six blocs afin de séparer clairement les responsabilités : ingestion, analyse statistique, Machine Learning, Deep Learning/NLP, serving et gouvernance.

> Le score de screening est un outil d'orientation. Il ne constitue pas un diagnostic médical. Le sentiment d'un avis ne mesure pas l'efficacité clinique d'un médicament.

## Architecture technique

- **Python 3.11** ;
- **Java 11 + Spark 3.5.7** pour les traitements distribués ;
- **MinIO** pour les zones `raw / interim / processed` ;
- **PostgreSQL** pour la donnée tabulaire finale du pipeline BRFSS ;
- **scikit-learn** pour le Machine Learning structuré ;
- **TensorFlow/Keras + Transformers** pour le NLP / Deep Learning ;
- **MLflow** pour le tracking et le versioning des modèles ;
- **FastAPI** pour le serving ;
- **Streamlit** pour l'interface utilisateur ;
- **Docker Compose** pour l'environnement local multi-services ;
- **Hugging Face Docker Space** pour la prévisualisation publique de l'application.

L'image Docker commune s'appelle `diabetes-ds-runtime:latest`.

## Organisation

```text
.
├── Bloc1/   # ingestion, Data Lake, Spark, PostgreSQL
├── Bloc2/   # statistiques et visualisations
├── Bloc3/   # ML supervisé + segmentation
├── Bloc4/   # NLP / Deep Learning / génération de texte
├── Bloc5/   # MLflow, FastAPI, Streamlit, déploiement
├── Bloc6/   # gouvernance technique, risques, données et KPI
├── config.py
├── docker-compose.yml
├── Dockerfile
└── .env.example
```

## Démarrage local

```powershell
Copy-Item .env.example .env
docker compose up -d --build
docker compose ps
```

Interfaces locales :

| Service | Adresse |
|---|---|
| Jupyter | `http://localhost:8888` |
| Spark Master | `http://localhost:8080` |
| Spark Worker 1 | `http://localhost:8081` |
| Spark Worker 2 | `http://localhost:8082` |
| MinIO Console | `http://localhost:9001` |
| PostgreSQL | `localhost:5432` |
| MLflow | `http://localhost:5000` |
| FastAPI / Swagger | `http://localhost:8000/docs` |
| Streamlit | `http://localhost:8501` |

Le token Jupyter et les secrets locaux sont définis dans `.env` et ne sont pas versionnés.

## Pipelines

### Bloc 1 — Ingestion et ETL BRFSS

```powershell
docker compose --profile bloc1 run --rm --use-aliases bloc1-pipeline
```

### Bloc 2 — Analyse statistique

```powershell
docker compose --profile bloc2 run --rm --use-aliases bloc2-analysis
```

### Bloc 3 — Machine Learning

```powershell
docker compose --profile bloc3 run --rm --use-aliases bloc3-training
```

### Bloc 4 — Sentiment, modèle pré-entraîné et génération

```powershell
docker compose --profile bloc4 run --rm bloc4-training
docker compose --profile bloc4-pretrained run --rm bloc4-pretrained
docker compose --profile bloc4-gan run --rm bloc4-gan
docker compose --profile bloc4-augmentation run --rm bloc4-augmentation
```

### Bloc 5 — Enregistrement des modèles et tests

```powershell
docker compose --profile register run --rm register-models
docker compose --profile tests run --rm tests
```

## Data Lake

```text
raw/
├── brfss2023/
└── drug_reviews/

interim/
├── brfss2023/
└── drug_reviews/

processed/
├── brfss2023/
└── drug_reviews/
```

Les gros fichiers sources et les répertoires de travail sont reconstruits par les pipelines et ne sont pas versionnés.

## Modèles servis

- `Bloc3/data/outputs/models/screening_pipeline.joblib`
- `Bloc3/data/outputs/models/screening_metadata.json`
- `Bloc4/data/outputs/models/tfidf_dense.keras`
- `Bloc4/data/outputs/models/tfidf_vectorizer.joblib`
- `Bloc4/data/outputs/metrics/sentiment_metadata.json`

MLflow conserve le tracking et les versions. L'API charge volontairement les artefacts locaux validés afin de rester indépendante du serveur MLflow au runtime.

## Déploiement public

Le package autonome est dans `Bloc5/deployment/huggingface_space/`.

Prévisualisation publique actuelle :
`https://huggingface.co/spaces/fikhadriouene/diabete_screening`

Le stockage local des avis ajoutés dans le Space n'est pas une persistance durable. Une exploitation réelle nécessiterait un stockage externe, une authentification, une politique de conservation et des mécanismes d'observabilité adaptés.

## Limites actuelles

- BRFSS est déclaratif et porte sur une population américaine ;
- le modèle de screening est destiné à l'orientation, pas au diagnostic ;
- la génération SeqGAN reste expérimentale et ses sorties ne sont pas promues comme données d'entraînement ;
- le Space public est une prévisualisation, pas une infrastructure clinique ni un service à SLA ;
- les entrées libres peuvent contenir des données sensibles : un environnement réel doit appliquer des contrôles de confidentialité et de conservation adaptés.

## Arrêt

```powershell
docker compose down
```

Utiliser `docker compose down -v` uniquement pour supprimer également les volumes persistants locaux.
