# Déploiement Hugging Face Docker Space

Le package `huggingface_space/` embarque uniquement les composants nécessaires à l'inférence publique : Streamlit, FastAPI, les artefacts de modèles et les données nécessaires à la liste des médicaments.

## Architecture

```text
Utilisateur
   ↓
Streamlit :7860
   ↓ HTTP local
FastAPI :8000
   ↓
Artefacts modèles
```

Spark, MinIO, PostgreSQL, Jupyter et MLflow restent dans l'environnement de construction et d'analyse ; ils ne sont pas nécessaires dans le conteneur public.

## Publication

```powershell
python -m pip install -U huggingface_hub
hf auth login
hf upload <utilisateur>/<nom-du-space> Bloc5/deployment/huggingface_space . --repo-type=space --delete="*" --commit-message="Deploy diabetes data science app"
```

Prévisualisation actuelle :
`https://huggingface.co/spaces/fikhadriouene/diabete_screening`

Aucun token Hugging Face n'est stocké dans le dépôt.

## Persistance

`data/reviews_drugs.csv` est local au conteneur et peut être réinitialisé. Pour un usage durable, remplacer ce mécanisme par un stockage externe avec politique de conservation et contrôle d'accès.
