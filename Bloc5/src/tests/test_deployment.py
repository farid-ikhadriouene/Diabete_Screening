from pathlib import Path


def test_huggingface_space_package_is_complete():
    space = Path(__file__).resolve().parents[2] / "deployment" / "huggingface_space"
    required = [
        "README.md", "Dockerfile", "start.sh", "requirements.txt", "config.py",
        "src/api.py", "src/app.py", "models/screening_pipeline.joblib",
        "models/screening_metadata.json", "models/tfidf_dense.keras",
        "models/tfidf_vectorizer.joblib", "models/sentiment_metadata.json",
        "data/diabetes_reviews.parquet", "data/reviews_drugs.csv",
    ]
    assert [name for name in required if not (space / name).exists()] == []


def test_huggingface_space_uses_docker_and_port_7860():
    space = Path(__file__).resolve().parents[2] / "deployment" / "huggingface_space"
    readme = (space / "README.md").read_text(encoding="utf-8")
    dockerfile = (space / "Dockerfile").read_text(encoding="utf-8")
    assert "sdk: docker" in readme
    assert "app_port: 7860" in readme
    assert "EXPOSE 7860" in dockerfile
