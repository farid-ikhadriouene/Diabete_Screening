# 06 — Décisions et veille technologique

La veille sert à vérifier que les composants restent adaptés aux besoins du projet et à identifier les évolutions à prévoir.

| Besoin | Technologie | Justification | Évolution possible |
|---|---|---|---|
| Conteneurisation | Docker Compose | environnement local reproductible multi-services | orchestrateur managé si haute disponibilité requise |
| Stockage objet | MinIO | API compatible S3 et zones RAW/INTERIM/PROCESSED | stockage objet cloud |
| Traitement distribué | Spark 3.5.7 | pipeline capable de répartir les transformations | Pandas/Polars pour petit volume, cluster managé pour gros volume |
| SQL | PostgreSQL | accès relationnel standard | service PostgreSQL managé |
| ML structuré | scikit-learn | pipelines, CV et sérialisation simples | plateforme ML managée si cycle de vie plus complexe |
| NLP/DL | TensorFlow + Transformers | modèles Dense et pré-entraînés | modèles plus récents selon coût/latence |
| Tracking | MLflow | expériences, métadonnées et Registry | backend distant / MLOps managé |
| API | FastAPI | Pydantic + OpenAPI | gateway / auth / rate limiting |
| Interface | Streamlit | interface légère | frontend dédié |
| Déploiement public | Hugging Face Docker Space | prévisualisation autonome | plateforme cloud avec SLA et stockage durable |

## Sources techniques suivies

- Docker Compose : https://docs.docker.com/compose/
- Spark : https://spark.apache.org/docs/3.5.7/
- MLflow Model Registry : https://mlflow.org/docs/latest/ml/model-registry/
- FastAPI : https://fastapi.tiangolo.com/
- Hugging Face Docker Spaces : https://huggingface.co/docs/hub/spaces-sdks-docker
- scikit-learn model persistence : https://scikit-learn.org/stable/model_persistence.html

## Décisions actuelles

- conserver Docker Compose pour l'environnement local ;
- garder les versions de runtime figées pour la compatibilité des artefacts ;
- utiliser MLflow pour la traçabilité sans le rendre obligatoire au serving ;
- considérer Hugging Face comme une prévisualisation publique, pas comme le stockage persistant du produit ;
- ne promouvoir aucune donnée synthétique sans contrôle de qualité.
