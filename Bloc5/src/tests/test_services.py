import numpy as np

from src.schemas import DrugReviewRequest, ScreeningRequest, SentimentRequest
from src.services import add_drug_review, drug_review_summary, list_drugs, predict_screening, predict_sentiment
from utils.text import clean_text


class FakeScreeningModel:
    def predict_proba(self, dataframe):
        return np.array([[0.30, 0.70]])


class FakeScreeningManager:
    screening_metadata = {"threshold": 0.47, "model_name": "random_forest_optimized"}

    def load_screening(self):
        return FakeScreeningModel()


class FakeVectorizer:
    def transform(self, texts):
        return self

    def toarray(self):
        return np.array([[0.2, 0.8]], dtype="float32")


class FakeSentimentModel:
    def predict(self, x_input, verbose=0):
        return np.array([[0.84]])


class FakeSentimentManager:
    sentiment_vectorizer = FakeVectorizer()

    def load_sentiment(self):
        return FakeSentimentModel()


def screening_payload():
    return ScreeningRequest(
        bmi=30,
        mental_health_days=0,
        physical_health_days=0,
        general_health=3,
        age_group=8,
        education=5,
        income=7,
        sex=0,
        medical_cost_barrier=0,
        current_smoker=0,
        physical_inactivity=0,
        high_blood_pressure=1,
        high_cholesterol=1,
        heavy_drinking=0,
    )


def test_clean_text_matches_training_rule():
    assert clean_text("Great <b>Drug</b>! HéLPed me.") == "great drug helped me"


def test_screening_prediction_uses_saved_threshold():
    result = predict_screening(screening_payload(), FakeScreeningManager())
    assert result["risk_score"] == 0.70
    assert result["operational_threshold"] == 0.47
    assert result["screening_orientation"] is True
    assert result["model_name"] == "random_forest_optimized"


def test_sentiment_prediction_uses_tfidf_dense():
    payload = SentimentRequest(review="This medication worked very well for me")
    result = predict_sentiment(payload, FakeSentimentManager())
    assert result["sentiment"] == "positive"
    assert result["positive_probability"] == 0.84
    assert result["model_name"] == "tfidf_dense"


def test_sentiment_rejects_text_too_short_after_cleaning():
    payload = SentimentRequest(review="!!!!!!!!!!!!")
    try:
        predict_sentiment(payload, FakeSentimentManager())
    except ValueError as exc:
        assert "10 characters" in str(exc)
    else:
        raise AssertionError("A cleaned text shorter than 10 characters must be rejected")



def test_list_drugs_and_summary_from_csv(tmp_path):
    source = tmp_path / "reviews.csv"
    source.write_text(
        "drugName,sentiment\nMetformin,1\nMetformin,0\nInsulin,1\n",
        encoding="utf-8",
    )
    store = tmp_path / "added.csv"
    store.write_text(
        "created_at,drug_name,review,sentiment,positive_probability\n",
        encoding="utf-8",
    )

    assert list_drugs(source, store) == ["Insulin", "Metformin"]
    summary = drug_review_summary(source, store)
    assert [row["drug_name"] for row in summary] == ["Insulin", "Metformin"]
    by_drug = {row["drug_name"]: row for row in summary}
    assert by_drug["Metformin"]["positive_reviews"] == 1
    assert by_drug["Metformin"]["negative_reviews"] == 1
    assert by_drug["Metformin"]["total_reviews"] == 2


def test_add_drug_review_saves_predicted_sentiment(tmp_path):
    source = tmp_path / "reviews.csv"
    source.write_text(
        "drugName,sentiment\nMetformin,1\n",
        encoding="utf-8",
    )
    store = tmp_path / "added.csv"
    payload = DrugReviewRequest(
        drug_name="Metformin",
        review="This medication worked very well for me",
    )

    result = add_drug_review(
        payload,
        FakeSentimentManager(),
        source_path=source,
        store_path=store,
    )
    assert result["drug_name"] == "Metformin"
    assert result["sentiment"] == "positive"

    summary = drug_review_summary(source, store)
    metformin = next(row for row in summary if row["drug_name"] == "Metformin")
    assert metformin["positive_reviews"] == 2
    assert metformin["negative_reviews"] == 0

def test_reviews_drugs_summary_is_alphabetical_case_insensitive(tmp_path):
    source = tmp_path / "reviews.csv"
    source.write_text(
        "drugName,sentiment\nzeta,1\nAlpha,1\nbeta,0\n",
        encoding="utf-8",
    )
    store = tmp_path / "added.csv"
    store.write_text(
        "created_at,drug_name,review,sentiment,positive_probability\n",
        encoding="utf-8",
    )

    summary = drug_review_summary(source, store)
    assert [row["drug_name"] for row in summary] == ["Alpha", "beta", "zeta"]

