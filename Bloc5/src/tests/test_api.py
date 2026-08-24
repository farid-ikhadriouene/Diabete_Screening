from fastapi.testclient import TestClient

from src.api import app

client = TestClient(app)


def test_root_lists_application_endpoints():
    response = client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert body["health"] == "/health"
    assert body["models"] == "/models"
    assert body["drugs"] == "/drugs"
    assert body["add_review"] == "/reviews"
    assert body["reviews_drugs"] == "/reviews/drugs"


def test_health_reports_model_artifacts():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert "screening_model_available" in body
    assert "sentiment_model_available" in body
    assert "postgres_available" not in body


def test_models_declares_tfidf_dense():
    response = client.get("/models")
    assert response.status_code == 200
    assert response.json()["sentiment"]["model"] == "tfidf_dense"


def test_sentiment_schema_rejects_short_review():
    response = client.post("/sentiment/predict", json={"review": "short"})
    assert response.status_code == 422


def test_drug_review_schema_rejects_short_review():
    response = client.post(
        "/reviews",
        json={"drug_name": "Metformin", "review": "short"},
    )
    assert response.status_code == 422
