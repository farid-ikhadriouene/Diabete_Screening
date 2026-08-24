"""TF-IDF + réseau Dense TensorFlow/Keras pour la classification de sentiment."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.utils.class_weight import compute_class_weight

from config import (
    BATCH_SIZE,
    DENSE_EPOCHS,
    FIGURES_DIR,
    METRICS_DIR,
    MODEL_DIR,
    RANDOM_SEED,
    TFIDF_MAX_FEATURES,
)
from src.evaluate import compute_binary_metrics, evaluate_binary_classifier
from utils.logger import get_logger
from utils.plots import save_history

LOGGER = get_logger(__name__)


def build_dense_model(input_dim: int) -> tf.keras.Model:
    """Réseau Dense simple, proche du TP TensorFlow du corpus."""
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.4),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_tfidf_dense(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    artifact_prefix: str = "tfidf_dense",
) -> dict:
    """Entraîne un modèle TF-IDF + Dense et l'évalue.

    ``artifact_prefix`` permet de lancer une expérience complémentaire (par
    exemple avec augmentation BERT) sans écraser le modèle de production
    ``tfidf_dense`` utilisé par le Bloc 5.
    """
    tf.keras.utils.set_random_seed(RANDOM_SEED)

    vectorizer = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=(1, 2),
        lowercase=True,
        min_df=2,
        norm="l2",
    )

    x_train = vectorizer.fit_transform(train_df["review_clean"]).toarray().astype("float32")
    x_val = vectorizer.transform(val_df["review_clean"]).toarray().astype("float32")
    x_test = vectorizer.transform(test_df["review_clean"]).toarray().astype("float32")

    y_train = train_df["sentiment"].to_numpy(dtype="float32")
    y_val = val_df["sentiment"].to_numpy(dtype="float32")
    y_test = test_df["sentiment"].to_numpy(dtype="int32")

    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array([0, 1]),
        y=train_df["sentiment"].to_numpy(),
    )
    class_weight = {0: float(weights[0]), 1: float(weights[1])}

    model = build_dense_model(x_train.shape[1])

    # Même principe que le TP TensorFlow : on surveille val_loss et on restaure
    # les meilleurs poids. Aucun callback supplémentaire n'est nécessaire ici.
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1,
    )

    LOGGER.info("Entraînement TF-IDF + Dense")
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=DENSE_EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weight,
        callbacks=[early_stopping],
        verbose=1,
    )

    # EarlyStopping a déjà restauré les meilleurs poids. Un seul fichier modèle suffit.
    model.save(str(MODEL_DIR / f"{artifact_prefix}.keras"))
    vectorizer_name = (
        "tfidf_vectorizer.joblib"
        if artifact_prefix == "tfidf_dense"
        else f"{artifact_prefix}_vectorizer.joblib"
    )
    joblib.dump(vectorizer, MODEL_DIR / vectorizer_name)
    save_history(history, FIGURES_DIR / f"{artifact_prefix}_history.png")

    validation_probabilities = model.predict(
        x_val, batch_size=BATCH_SIZE, verbose=0
    ).reshape(-1)
    validation_metrics = compute_binary_metrics(
        y_val.astype("int32"),
        validation_probabilities,
        artifact_prefix,
    )

    test_probabilities = model.predict(
        x_test, batch_size=BATCH_SIZE, verbose=0
    ).reshape(-1)
    test_metrics = evaluate_binary_classifier(
        y_test,
        test_probabilities,
        artifact_prefix,
        METRICS_DIR,
        FIGURES_DIR,
    )

    return {
        "model": model,
        "vectorizer": vectorizer,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
    }
