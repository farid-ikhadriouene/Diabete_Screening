"""Mesures simples de qualité pour les textes générés par le SeqGAN."""

from __future__ import annotations

from collections import Counter


def _tokens(text: str) -> list[str]:
    return [token for token in str(text).strip().split() if token]


def longest_word_run(text: str) -> int:
    """Retourne la plus longue répétition consécutive d'un même token."""
    tokens = _tokens(text)
    if not tokens:
        return 0
    best = current = 1
    for previous, current_token in zip(tokens, tokens[1:]):
        if current_token.casefold() == previous.casefold():
            current += 1
            best = max(best, current)
        else:
            current = 1
    return best


def _bigrams(text: str) -> list[tuple[str, str]]:
    tokens = [token.casefold() for token in _tokens(text)]
    return list(zip(tokens, tokens[1:]))


def compute_sequence_quality(generated_texts: list[str], real_texts: list[str]) -> dict:
    """Calcule des indicateurs lisibles de diversité et de structure locale.

    Ces indicateurs sont des proxys automatiques : ils ne remplacent pas une
    inspection humaine de la qualité linguistique.
    """
    cleaned = [str(text).strip() for text in generated_texts]
    non_empty = [text for text in cleaned if text]
    total = len(cleaned)

    unique_count = len(set(text.casefold() for text in non_empty))
    uniqueness_rate = unique_count / total if total else 0.0
    non_empty_rate = len(non_empty) / total if total else 0.0

    token_counts = [len(_tokens(text)) for text in non_empty]
    token_diversities = [
        len(set(token.casefold() for token in _tokens(text))) / len(_tokens(text))
        for text in non_empty
        if _tokens(text)
    ]
    run_ratios = [
        longest_word_run(text) / len(_tokens(text))
        for text in non_empty
        if _tokens(text)
    ]

    real_bigrams = set()
    for text in real_texts:
        real_bigrams.update(_bigrams(text))

    overlap_rates = []
    for text in non_empty:
        bigrams = _bigrams(text)
        if not bigrams:
            overlap_rates.append(0.0)
        else:
            overlap_rates.append(sum(bg in real_bigrams for bg in bigrams) / len(bigrams))

    generated_tokens = [token.casefold() for text in non_empty for token in _tokens(text)]
    lexical_counter = Counter(generated_tokens)
    lexical_diversity = (
        len(lexical_counter) / len(generated_tokens) if generated_tokens else 0.0
    )

    readable_proxy = [
        len(_tokens(text)) >= 4
        and sum(token.replace("'", "").isalpha() for token in _tokens(text)) >= 4
        for text in non_empty
    ]

    def mean(values: list[float]) -> float:
        return float(sum(values) / len(values)) if values else 0.0

    metrics = {
        "samples": total,
        "non_empty_rate": float(non_empty_rate),
        "unique_count": int(unique_count),
        "uniqueness_rate": float(uniqueness_rate),
        "average_token_count": mean([float(value) for value in token_counts]),
        "average_within_text_token_diversity": mean(token_diversities),
        "global_lexical_diversity": float(lexical_diversity),
        "average_longest_word_run_ratio": mean(run_ratios),
        "average_real_bigram_overlap": mean(overlap_rates),
        "readable_proxy_rate": mean([float(value) for value in readable_proxy]),
        "human_inspection_required": True,
    }
    metrics["mode_collapse_warning"] = bool(
        metrics["uniqueness_rate"] < 0.50
        or metrics["average_longest_word_run_ratio"] > 0.40
    )
    return metrics
