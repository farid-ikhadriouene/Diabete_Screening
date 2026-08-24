# Versions du runtime Docker commun

Le runtime local partagé par Jupyter, Spark, les blocs d'analyse et le Bloc 5 est fixé aux versions suivantes :

- Python **3.11** ;
- Java **11** (`openjdk-11-jdk-headless`) ;
- Apache Spark / PySpark **3.5.7** ;
- Scikit-learn **1.8.0**.

Le `Dockerfile` vérifie ces versions pendant le build. Les valeurs de build sont également exposées dans `.env.example` et transmises par `docker-compose.yml`.

## Vérification locale

Depuis la racine du projet :

```powershell
Copy-Item .env.example .env
docker compose build --no-cache jupyter
docker compose run --rm --no-deps jupyter bash -lc "python3 --version && java -version && spark-submit --version && python3 -c 'import sklearn; print(\"scikit-learn\", sklearn.__version__)'"
```

Le Space Hugging Face conserve son propre conteneur d'inférence basé sur Python 3.11.
