# Bloc 5 — Serving, tracking et application web

Ce bloc expose les modèles des Blocs 3 et 4 avec FastAPI et Streamlit, et utilise MLflow pour le tracking et le versioning.

## Architecture

```text
Artefact screening ─┐
                    ├→ ModelManager → FastAPI → Streamlit
Artefact sentiment ─┘

Artefacts modèles → MLflow Tracking / Registry
```

L'API charge les artefacts locaux validés. MLflow n'est pas une dépendance du chemin d'inférence, ce qui permet au package Hugging Face de rester autonome.

## FastAPI

Routes :

- `GET /`
- `GET /health`
- `GET /models`
- `GET /drugs`
- `GET /reviews/drugs`
- `POST /reviews`
- `POST /screening/predict`
- `POST /sentiment/predict`

Swagger local : `http://localhost:8000/docs`.

## Streamlit

Trois onglets :

- `Diabetes Screening` ;
- `Drug Review Sentiment` ;
- `reviews_drugs`.

Le score de screening est présenté comme une orientation et non comme un diagnostic. Le sentiment prédit n'est pas présenté comme une mesure d'efficacité clinique.

## MLflow

```powershell
docker compose --profile register run --rm register-models
```

MLflow enregistre les paramètres, métriques, métadonnées et versions des deux modèles.

## Persistance des avis

- le screening n'est pas persisté ;
- `POST /sentiment/predict` ne persiste pas le texte ;
- `POST /reviews` ajoute explicitement un avis à `data/outputs/reviews_drugs.csv`.

Ce fichier est un stockage local applicatif. Dans le Space Hugging Face, il peut être réinitialisé lors d'un rebuild ou d'un redémarrage. Une exploitation réelle doit utiliser un stockage persistant externe et des contrôles de sécurité adaptés.

## Tests

```powershell
docker compose --profile tests run --rm tests
```

## Déploiement

Le package Hugging Face autonome est dans `deployment/huggingface_space/`.

Prévisualisation actuelle : `https://huggingface.co/spaces/fikhadriouene/diabete_screening`.

Les instructions de publication sont dans `deployment/README.md`.
