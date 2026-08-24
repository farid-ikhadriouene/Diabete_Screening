"""Expérience complémentaire : data augmentation textuelle avec BERT masqué.

Cette expérience est indépendante du SeqGAN. Elle explore une approche plus
adaptée au texte : partir d'un avis réel, masquer un mot non critique, demander à
un modèle de langage pré-entraîné une substitution plausible, puis mesurer si les
variantes apportent quelque chose au classifieur de sentiment.

Le modèle principal de production n'est jamais écrasé : le réentraînement augmenté
sauvegarde des artefacts préfixés ``tfidf_dense_bert_augmented``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from transformers import AutoTokenizer, TFAutoModelForMaskedLM

from config import (
    BERT_AUG_MAX_LENGTH,
    BERT_AUG_MAX_REVIEWS,
    BERT_AUG_MODEL,
    BERT_AUG_RETRAIN,
    BERT_AUG_TOP_K,
    BLOC4_AUGMENTATION_DIR,
    METRICS_DIR,
    MODEL_DIR,
    RANDOM_SEED,
)
from src.data import prepare_datasets
from src.tfidf_dense import train_tfidf_dense
from utils.logger import get_logger

LOGGER = get_logger(__name__)

# On évite de masquer les mots qui portent souvent directement la polarité.
# Le but est de créer une variante locale, pas de changer volontairement le label.
PROTECTED_SENTIMENT_WORDS = {
    "amazing", "awful", "bad", "best", "better", "excellent", "good",
    "great", "hate", "horrible", "love", "painful", "perfect", "poor",
    "terrible", "worse", "worst", "wonderful", "effective", "ineffective",
    "helped", "helpful", "nausea", "nauseous", "side", "effects", "effect",
}

WORD_PATTERN = re.compile(r"\b[A-Za-z][A-Za-z'-]{3,}\b")


def choose_masked_review(text: str, mask_token: str, rng: np.random.Generator) -> dict | None:
    """Masque un mot suffisamment long et non protégé, en conservant la ponctuation."""
    candidates = []
    for match in WORD_PATTERN.finditer(text):
        word = match.group(0)
        if word.casefold() in PROTECTED_SENTIMENT_WORDS:
            continue
        candidates.append((match.start(), match.end(), word))

    if not candidates:
        return None

    start, end, original_word = candidates[int(rng.integers(0, len(candidates)))]
    masked = f"{text[:start]}{mask_token}{text[end:]}"
    return {
        "masked_review": masked,
        "original_word": original_word,
    }


def _valid_replacement(tokenizer, token_id: int, original_word: str) -> str | None:
    token = tokenizer.convert_ids_to_tokens(int(token_id))
    if token is None or token.startswith("##"):
        return None
    replacement = tokenizer.convert_tokens_to_string([token]).strip()
    if not re.fullmatch(r"[A-Za-z][A-Za-z'-]*", replacement):
        return None
    if replacement.casefold() == original_word.casefold():
        return None
    return replacement


def fill_one_mask(
    masked_review: str,
    original_word: str,
    tokenizer,
    model,
) -> dict | None:
    """Propose une substitution BERT en gardant la première proposition exploitable."""
    encoded = tokenizer(
        masked_review,
        return_tensors="tf",
        truncation=True,
        max_length=BERT_AUG_MAX_LENGTH,
    )
    input_ids = encoded["input_ids"][0]
    positions = tf.where(input_ids == tokenizer.mask_token_id)
    if int(tf.shape(positions)[0].numpy()) != 1:
        return None

    mask_index = int(positions[0, 0].numpy())
    logits = model(**encoded, training=False).logits[0, mask_index]
    top = tf.math.top_k(logits, k=BERT_AUG_TOP_K)
    probabilities = tf.nn.softmax(logits)

    for token_id in top.indices.numpy().tolist():
        replacement = _valid_replacement(tokenizer, token_id, original_word)
        if replacement is None:
            continue
        augmented = masked_review.replace(tokenizer.mask_token, replacement, 1)
        return {
            "augmented_review": augmented,
            "replacement": replacement,
            "replacement_probability": float(probabilities[int(token_id)].numpy()),
        }
    return None


def stratified_sample(train_df: pd.DataFrame, max_rows: int) -> pd.DataFrame:
    """Échantillon équilibré par sentiment pour ne pas amplifier la classe majoritaire."""
    if len(train_df) <= max_rows:
        return train_df.sample(frac=1.0, random_state=RANDOM_SEED)

    per_class = max_rows // 2
    parts = []
    for label in (0, 1):
        group = train_df[train_df["sentiment"] == label]
        n = min(per_class, len(group))
        parts.append(group.sample(n=n, random_state=RANDOM_SEED + label))

    sampled = pd.concat(parts, ignore_index=False)
    remaining = max_rows - len(sampled)
    if remaining > 0:
        pool = train_df.drop(index=sampled.index)
        if len(pool) > 0:
            sampled = pd.concat(
                [sampled, pool.sample(n=min(remaining, len(pool)), random_state=RANDOM_SEED + 9)]
            )
    return sampled.sample(frac=1.0, random_state=RANDOM_SEED)


def classifier_consistency(augmented_df: pd.DataFrame) -> dict:
    """Utilise le classifieur existant uniquement comme contrôle de cohérence."""
    vectorizer_path = MODEL_DIR / "tfidf_vectorizer.joblib"
    model_path = MODEL_DIR / "tfidf_dense.keras"
    if not vectorizer_path.exists() or not model_path.exists() or augmented_df.empty:
        return {"available": False}

    vectorizer = joblib.load(vectorizer_path)
    classifier = tf.keras.models.load_model(model_path)

    x_original = vectorizer.transform(augmented_df["original_review"]).toarray().astype("float32")
    x_augmented = vectorizer.transform(augmented_df["augmented_review"]).toarray().astype("float32")
    p_original = classifier.predict(x_original, verbose=0).reshape(-1)
    p_augmented = classifier.predict(x_augmented, verbose=0).reshape(-1)
    pred_original = (p_original >= 0.5).astype(int)
    pred_augmented = (p_augmented >= 0.5).astype(int)
    target = augmented_df["sentiment"].to_numpy(dtype=int)

    return {
        "available": True,
        "prediction_consistency_rate": float(np.mean(pred_original == pred_augmented)),
        "augmented_target_agreement_rate": float(np.mean(pred_augmented == target)),
        "mean_absolute_probability_shift": float(np.mean(np.abs(p_original - p_augmented))),
    }


def _baseline_test_metrics() -> dict | None:
    path = METRICS_DIR / "tfidf_dense_metrics.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    tf.keras.utils.set_random_seed(RANDOM_SEED)
    rng = np.random.default_rng(RANDOM_SEED)
    BLOC4_AUGMENTATION_DIR.mkdir(parents=True, exist_ok=True)

    paths = prepare_datasets()
    train_df = pd.read_parquet(paths["train"])
    val_df = pd.read_parquet(paths["validation"])
    test_df = pd.read_parquet(paths["test"])
    selected = stratified_sample(train_df, BERT_AUG_MAX_REVIEWS)

    LOGGER.info("Chargement du masked language model %s", BERT_AUG_MODEL)
    tokenizer = AutoTokenizer.from_pretrained(BERT_AUG_MODEL)
    model = TFAutoModelForMaskedLM.from_pretrained(BERT_AUG_MODEL)
    if tokenizer.mask_token is None:
        raise ValueError(f"Le tokenizer {BERT_AUG_MODEL} ne fournit pas de mask token.")

    rows = []
    for index, row in selected.iterrows():
        original_review = str(row["review_clean"])[:4000]
        masked = choose_masked_review(original_review, tokenizer.mask_token, rng)
        if masked is None:
            continue
        filled = fill_one_mask(
            masked["masked_review"],
            masked["original_word"],
            tokenizer,
            model,
        )
        if filled is None:
            continue
        rows.append(
            {
                "source_index": int(index),
                "sentiment": int(row["sentiment"]),
                "original_review": original_review,
                "masked_review": masked["masked_review"],
                "original_word": masked["original_word"],
                **filled,
            }
        )

    augmented_df = pd.DataFrame(rows)
    augmented_path = BLOC4_AUGMENTATION_DIR / "bert_augmented_reviews.csv"
    augmented_df.to_csv(augmented_path, index=False, encoding="utf-8")

    successful = len(augmented_df)
    requested = len(selected)
    unique_reviews = int(augmented_df["augmented_review"].nunique()) if successful else 0
    quality = {
        "requested_reviews": requested,
        "generated_reviews": successful,
        "success_rate": float(successful / requested) if requested else 0.0,
        "unique_reviews": unique_reviews,
        "uniqueness_rate": float(unique_reviews / successful) if successful else 0.0,
        "changed_rate": float(
            np.mean(augmented_df["original_review"] != augmented_df["augmented_review"])
        ) if successful else 0.0,
        "class_counts": (
            {str(k): int(v) for k, v in augmented_df["sentiment"].value_counts().sort_index().items()}
            if successful else {}
        ),
        "classifier_consistency": classifier_consistency(augmented_df),
    }

    comparison = {
        "experiment": "BERT masked-language-model text augmentation",
        "model": BERT_AUG_MODEL,
        "does_not_replace_gan_c4_4": True,
        "quality": quality,
        "baseline_test_metrics": _baseline_test_metrics(),
        "augmented_test_metrics": None,
        "delta": None,
        "production_model_replaced": False,
    }

    if BERT_AUG_RETRAIN and successful:
        LOGGER.info("Réentraînement contrôlé TF-IDF + Dense avec %s variantes", successful)
        synthetic = selected.iloc[:0].copy()
        source_rows = train_df.loc[augmented_df["source_index"].tolist()].copy().reset_index(drop=True)
        source_rows["review_clean"] = augmented_df["augmented_review"].to_numpy()
        synthetic = source_rows
        augmented_train = pd.concat([train_df, synthetic], ignore_index=True)
        result = train_tfidf_dense(
            augmented_train,
            val_df,
            test_df,
            artifact_prefix="tfidf_dense_bert_augmented",
        )
        comparison["augmented_test_metrics"] = result["test_metrics"]
        baseline = comparison["baseline_test_metrics"]
        if baseline:
            comparison["delta"] = {
                metric: float(result["test_metrics"][metric] - baseline[metric])
                for metric in ("accuracy", "precision", "recall", "f1", "roc_auc")
                if metric in baseline and metric in result["test_metrics"]
            }

    comparison_path = BLOC4_AUGMENTATION_DIR / "bert_augmentation_comparison.json"
    comparison_path.write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    examples_path = BLOC4_AUGMENTATION_DIR / "bert_augmentation_examples.txt"
    with examples_path.open("w", encoding="utf-8") as file:
        for i, row in augmented_df.head(20).iterrows():
            file.write(f"ORIGINAL : {row['original_review']}\n")
            file.write(f"MASQUE   : {row['masked_review']}\n")
            file.write(f"AUGMENTE : {row['augmented_review']}\n")
            file.write(f"LABEL    : {int(row['sentiment'])}\n\n")

    LOGGER.info("Augmentation BERT terminée | %s", comparison)


if __name__ == "__main__":
    main()
