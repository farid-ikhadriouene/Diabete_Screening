import numpy as np

from src.bert_augmentation import choose_masked_review, stratified_sample
from src.seqgan_preprocess import (
    build_drug_terms,
    build_seqgan_corpus,
    extract_short_sentences,
    is_focused_medication_sentence,
    normalize_contractions,
    summarize_corpus_filter,
    tokenize_seqgan_text,
)
from src.seqgan_quality import compute_sequence_quality, longest_word_run


def test_longest_word_run():
    assert longest_word_run("drug drug drug helped") == 3
    assert longest_word_run("") == 0


def test_quality_detects_obvious_collapse():
    texts = ["drug drug drug drug"] * 3
    metrics = compute_sequence_quality(texts, ["this drug helped my pain"])
    assert metrics["mode_collapse_warning"] is True
    assert metrics["uniqueness_rate"] < 0.5


def test_quality_accepts_diverse_short_fragments():
    texts = [
        "medicine helped my pain",
        "treatment caused mild nausea",
        "drug worked well today",
    ]
    real = [
        "this medicine helped my pain today",
        "the treatment caused mild nausea",
        "the drug worked well for me",
    ]
    metrics = compute_sequence_quality(texts, real)
    assert metrics["uniqueness_rate"] == 1.0
    assert metrics["mode_collapse_warning"] is False
    assert metrics["readable_proxy_rate"] == 1.0


def test_bigram_overlap_is_measured():
    metrics = compute_sequence_quality(
        ["medicine helped my pain"],
        ["this medicine helped my pain today"],
    )
    assert metrics["average_real_bigram_overlap"] > 0.5


def test_mask_does_not_replace_protected_sentiment_word():
    rng = np.random.default_rng(42)
    result = choose_masked_review(
        "this medicine was great during treatment", "[MASK]", rng
    )
    assert result is not None
    assert result["original_word"].casefold() != "great"
    assert "[MASK]" in result["masked_review"]


def test_stratified_sample_keeps_both_classes():
    import pandas as pd

    frame = pd.DataFrame(
        {
            "review_clean": [f"review {index}" for index in range(20)],
            "sentiment": [0] * 10 + [1] * 10,
        }
    )
    sampled = stratified_sample(frame, 8, random_state=42)
    counts = sampled["sentiment"].value_counts().to_dict()
    assert counts[0] == 4
    assert counts[1] == 4


def test_seqgan_contractions_are_expanded():
    text = "I've started Victoza. I don't feel sick and it didn't help."
    normalized = normalize_contractions(text)
    assert "i have started victoza" in normalized
    assert "i do not feel sick" in normalized
    assert "did not help" in normalized


def test_seqgan_tokenizer_removes_single_character_artifacts():
    tokens = tokenize_seqgan_text("i took the 5th dose and c g t with a meal")
    assert "i" in tokens
    assert "a" in tokens
    assert "c" not in tokens
    assert "g" not in tokens
    assert "t" not in tokens
    assert "th" not in tokens


def test_seqgan_uses_complete_short_sentences_without_truncation():
    text = (
        "I've started Victoza three months ago. "
        "It lowered my blood sugar quickly. "
        "This sentence is deliberately much too long for the configured sequence length and must not be arbitrarily truncated."
    )
    sentences = extract_short_sentences(text, min_tokens=5, max_tokens=10)
    assert "i have started victoza three months ago" in sentences
    assert "it lowered my blood sugar quickly" in sentences
    assert all(len(tokenize_seqgan_text(sentence)) <= 10 for sentence in sentences)
    assert not any(sentence.startswith("this sentence is deliberately") for sentence in sentences)


def test_seqgan_corpus_is_deduplicated():
    reviews = [
        "I started Victoza three months ago.",
        "I started Victoza three months ago!",
    ]
    corpus = build_seqgan_corpus(reviews, min_tokens=5, max_tokens=10)
    assert corpus == ["i started victoza three months ago"]


def test_seqgan_focused_filter_keeps_diabetes_medication_experience():
    drug_terms = build_drug_terms(["Victoza", "Trulicity", "Invokana"])
    assert is_focused_medication_sentence(
        "i started victoza three months ago", drug_terms
    )
    assert is_focused_medication_sentence(
        "this medication lowered my blood sugar", drug_terms
    )
    assert is_focused_medication_sentence(
        "i had nausea during the first week", drug_terms
    )


def test_seqgan_focused_filter_rejects_generic_or_dangling_fragments():
    drug_terms = build_drug_terms(["Victoza", "Trulicity"])
    assert not is_focused_medication_sentence(
        "the weather was nice this morning", drug_terms
    )
    assert not is_focused_medication_sentence(
        "i have been on victoza for", drug_terms
    )
    assert not is_focused_medication_sentence(
        "and this medication worked very well", drug_terms
    )


def test_seqgan_focused_corpus_retains_only_domain_sentences():
    reviews = [
        "I started Victoza three months ago. The weather was nice today.",
        "This medication lowered my blood sugar. I went shopping yesterday.",
    ]
    drugs = ["Victoza", "Metformin"]
    corpus = build_seqgan_corpus(
        reviews,
        min_tokens=5,
        max_tokens=10,
        drug_names=drugs,
        focused_only=True,
    )
    assert "i started victoza three months ago" in corpus
    assert "this medication lowered my blood sugar" in corpus
    assert all("weather" not in sentence for sentence in corpus)
    assert all("shopping" not in sentence for sentence in corpus)

    stats = summarize_corpus_filter(
        reviews, min_tokens=5, max_tokens=10, drug_names=drugs
    )
    assert stats["candidate_sentences"] == 3
    assert stats["focused_sentences"] == 2
    assert abs(stats["retention_rate"] - (2 / 3)) < 1e-12
