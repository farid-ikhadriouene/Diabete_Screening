"""Adaptation d'un modèle DistilBERT pré-entraîné aux reviews.

La logique suit la démo NLP du corpus (AutoTokenizer + modèle de classification),
avec la variante TensorFlow pour rester cohérent avec le Bloc 4.
"""

from __future__ import annotations

import json

import pandas as pd
import tensorflow as tf
from transformers import AutoTokenizer, TFAutoModelForSequenceClassification

from config import (
    FIGURES_DIR,
    METRICS_DIR,
    MODEL_DIR,
    PRETRAINED_BATCH_SIZE,
    PRETRAINED_EPOCHS,
    PRETRAINED_MODEL,
    PRETRAINED_TEST_MAX,
    PRETRAINED_TRAIN_MAX,
    RANDOM_SEED,
)
from src.data import prepare_datasets
from src.evaluate import evaluate_binary_classifier
from utils.logger import get_logger
from utils.plots import save_history

LOGGER = get_logger(__name__)
MAX_LENGTH = 256


def _sample(df: pd.DataFrame, max_rows: int) -> pd.DataFrame:
    if max_rows <= 0 or len(df) <= max_rows:
        return df.copy()
    return df.sample(max_rows, random_state=RANDOM_SEED).reset_index(drop=True)


def _encode(tokenizer, texts: pd.Series):
    return tokenizer(
        texts.tolist(),
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH,
        return_tensors="tf",
    )


def main() -> None:
    tf.keras.utils.set_random_seed(RANDOM_SEED)
    paths = prepare_datasets()
    train_df = _sample(pd.read_parquet(paths["train"]), PRETRAINED_TRAIN_MAX)
    val_df = _sample(pd.read_parquet(paths["validation"]), max(300, PRETRAINED_TEST_MAX // 2))
    test_df = _sample(pd.read_parquet(paths["test"]), PRETRAINED_TEST_MAX)

    LOGGER.info("Chargement du réseau pré-entraîné : %s", PRETRAINED_MODEL)
    tokenizer = AutoTokenizer.from_pretrained(PRETRAINED_MODEL)
    model = TFAutoModelForSequenceClassification.from_pretrained(
        PRETRAINED_MODEL,
        num_labels=2,
    )

    train_tokens = _encode(tokenizer, train_df["review_clean"])
    val_tokens = _encode(tokenizer, val_df["review_clean"])
    test_tokens = _encode(tokenizer, test_df["review_clean"])

    optimizer = tf.keras.optimizers.Adam(learning_rate=2e-5)
    model.compile(
        optimizer=optimizer,
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=1,
            restore_best_weights=True,
        )
    ]

    history = model.fit(
        dict(train_tokens),
        train_df["sentiment"].to_numpy(),
        validation_data=(dict(val_tokens), val_df["sentiment"].to_numpy()),
        epochs=PRETRAINED_EPOCHS,
        batch_size=PRETRAINED_BATCH_SIZE,
        callbacks=callbacks,
        verbose=1,
    )

    logits = model.predict(
        dict(test_tokens),
        batch_size=PRETRAINED_BATCH_SIZE,
        verbose=0,
    ).logits
    probabilities = tf.nn.softmax(logits, axis=-1).numpy()[:, 1]

    metrics = evaluate_binary_classifier(
        test_df["sentiment"].to_numpy(),
        probabilities,
        "distilbert_finetuned",
        METRICS_DIR,
        FIGURES_DIR,
    )
    save_history(history, FIGURES_DIR / "distilbert_history.png")

    model.save_pretrained(MODEL_DIR / "distilbert_finetuned")
    tokenizer.save_pretrained(MODEL_DIR / "distilbert_finetuned")
    with (METRICS_DIR / "distilbert_config.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "base_model": PRETRAINED_MODEL,
                "train_rows": len(train_df),
                "validation_rows": len(val_df),
                "test_rows": len(test_df),
                "epochs": PRETRAINED_EPOCHS,
                "metrics": metrics,
            },
            file,
            indent=2,
            ensure_ascii=False,
        )

    LOGGER.info("DistilBERT terminé. F1 test : %.3f", metrics["f1"])


if __name__ == "__main__":
    main()
