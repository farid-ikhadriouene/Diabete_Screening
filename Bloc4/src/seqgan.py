"""GAN séquentiel inspiré de SeqGAN pour générer de courts fragments d'avis.

L'objectif est de rester cohérent avec le thème d'analyse de sentiment tout en
utilisant un GAN réellement adapté aux séquences discrètes. Le générateur
travaille au niveau des mots et est entraîné en deux temps :

1. pré-entraînement supervisé comme modèle de langage ;
2. entraînement adversarial par policy gradient avec la récompense du
   discriminateur sur la séquence complète.

Cette version est volontairement plus simple que le papier SeqGAN original :
elle n'effectue pas de Monte-Carlo rollouts à chaque position. Cette simplification
réduit le coût d'entraînement et garde une implémentation maintenable.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from config import (
    GENERATED_DIR,
    MODEL_DIR,
    RANDOM_SEED,
    SEQGAN_ADVERSARIAL_EPOCHS,
    SEQGAN_BATCH_SIZE,
    SEQGAN_DISCRIMINATOR_LR,
    SEQGAN_DISCRIMINATOR_PRETRAIN_EPOCHS,
    SEQGAN_EMBEDDING_DIM,
    SEQGAN_GENERATOR_LR,
    SEQGAN_HIDDEN_DIM,
    SEQGAN_MAX_REVIEWS,
    SEQGAN_MIN_SENTENCE_TOKENS,
    SEQGAN_MAX_SEQUENCE_LENGTH,
    SEQGAN_PRETRAIN_EPOCHS,
    SEQGAN_SAMPLE_EVERY,
    SEQGAN_SAMPLES,
    SEQGAN_TEMPERATURE,
    SEQGAN_VOCAB_SIZE,
)
from src.data import prepare_datasets
from src.seqgan_preprocess import (
    build_seqgan_corpus,
    summarize_corpus_filter,
    tokenize_seqgan_text,
)
from src.seqgan_quality import compute_sequence_quality
from utils.logger import get_logger

LOGGER = get_logger(__name__)
PAD_ID = 0
OOV_ID = 1
START_ID = 2
END_ID = 3


class SeqGenerator(tf.keras.Model):
    """Petit générateur mot-à-mot : Embedding -> LSTM -> logits vocabulaire."""

    def __init__(self, vocab_size: int, embedding_dim: int, hidden_dim: int):
        super().__init__(name="seqgan_generator")
        self.embedding = tf.keras.layers.Embedding(vocab_size, embedding_dim)
        self.lstm = tf.keras.layers.LSTM(
            hidden_dim,
            return_sequences=True,
            return_state=True,
        )
        self.output_layer = tf.keras.layers.Dense(vocab_size)

    def call(self, token_ids: tf.Tensor, training: bool = False) -> tf.Tensor:
        embedded = self.embedding(token_ids)
        sequence_output, _, _ = self.lstm(embedded, training=training)
        return self.output_layer(sequence_output)

    def step(
        self,
        token_ids: tf.Tensor,
        states: tuple[tf.Tensor, tf.Tensor] | None,
        training: bool = False,
    ) -> tuple[tf.Tensor, tuple[tf.Tensor, tf.Tensor]]:
        embedded = self.embedding(token_ids)
        if states is None:
            output, h_state, c_state = self.lstm(embedded, training=training)
        else:
            output, h_state, c_state = self.lstm(
                embedded,
                initial_state=list(states),
                training=training,
            )
        logits = self.output_layer(output[:, -1, :])
        return logits, (h_state, c_state)


class SeqDiscriminator(tf.keras.Model):
    """Discriminateur de séquences : Embedding -> LSTM -> probabilité réel/faux."""

    def __init__(self, vocab_size: int, embedding_dim: int, hidden_dim: int):
        super().__init__(name="seqgan_discriminator")
        self.embedding = tf.keras.layers.Embedding(vocab_size, embedding_dim)
        self.lstm = tf.keras.layers.LSTM(hidden_dim)
        self.dropout = tf.keras.layers.Dropout(0.35)
        self.output_layer = tf.keras.layers.Dense(1, activation="sigmoid")

    def call(self, token_ids: tf.Tensor, training: bool = False) -> tf.Tensor:
        embedded = self.embedding(token_ids)
        features = self.lstm(embedded, training=training)
        features = self.dropout(features, training=training)
        return self.output_layer(features)


def tokenize_text(text: str) -> list[str]:
    """Alias local vers la tokenisation linguistique dédiée au SeqGAN."""
    return tokenize_seqgan_text(text)


def build_vocabulary(
    texts: list[str],
    vocab_size: int,
) -> tuple[dict[str, int], dict[int, str]]:
    """Construit le vocabulaire du train avec quatre identifiants réservés."""
    counter = Counter(token for text in texts for token in tokenize_text(text))
    limit = max(int(vocab_size) - 4, 1)
    words = [word for word, _ in counter.most_common(limit)]
    word_to_id = {"<pad>": PAD_ID, "<unk>": OOV_ID, "<start>": START_ID, "<end>": END_ID}
    for word in words:
        if word not in word_to_id:
            word_to_id[word] = len(word_to_id)
    id_to_word = {index: word for word, index in word_to_id.items()}
    return word_to_id, id_to_word


def encode_texts(
    texts: list[str],
    word_to_id: dict[str, int],
    max_length: int,
) -> np.ndarray:
    """Encode les avis sous la forme <start> tokens <end> + padding."""
    rows = []
    for text in texts:
        token_ids = [word_to_id.get(token, OOV_ID) for token in tokenize_text(text)]
        token_ids = token_ids[: max_length - 2]
        row = [START_ID] + token_ids + [END_ID]
        row += [PAD_ID] * (max_length - len(row))
        rows.append(row)
    return np.asarray(rows, dtype="int32")


def decode_sequence(
    sequence: np.ndarray | list[int],
    id_to_word: dict[int, str],
) -> str:
    """Transforme une séquence de tokens en texte lisible."""
    words = []
    for token_id in sequence:
        token_id = int(token_id)
        if token_id in {PAD_ID, START_ID}:
            continue
        if token_id == END_ID:
            break
        word = id_to_word.get(token_id)
        if word and word not in {"<unk>", "<start>", "<end>", "<pad>"}:
            words.append(word)
    return " ".join(words).strip()


def _masked_logits(
    logits: tf.Tensor,
    forbidden_ids: list[int],
) -> tf.Tensor:
    """Empêche le générateur de produire PAD/START/OOV en cours de phrase."""
    vocab_size = logits.shape[-1]
    if vocab_size is None:
        raise ValueError("La taille du vocabulaire doit être connue à la construction du modèle.")
    mask = tf.zeros((vocab_size,), dtype=logits.dtype)
    updates = tf.fill((len(forbidden_ids),), tf.cast(-1e9, logits.dtype))
    mask = tf.tensor_scatter_nd_update(
        mask,
        indices=tf.constant([[index] for index in forbidden_ids], dtype=tf.int32),
        updates=updates,
    )
    return logits + mask[tf.newaxis, :]


def sample_sequences(
    generator: SeqGenerator,
    batch_size: int | tf.Tensor,
    start_id: int,
    end_id: int,
    oov_id: int,
    max_length: int,
    temperature: float,
    training: bool,
    return_log_probs: bool = False,
) -> tuple[tf.Tensor, tf.Tensor | None, tf.Tensor | None]:
    """Échantillonne des phrases et, si demandé, les log-probabilités des choix."""
    batch_size = tf.cast(batch_size, tf.int32)
    current = tf.fill(
        tf.stack([batch_size, tf.constant(1, dtype=tf.int32)]),
        tf.cast(start_id, tf.int32),
    )
    sequences = [tf.squeeze(current, axis=1)]
    states = None
    active = tf.ones((batch_size,), dtype=tf.float32)
    log_prob_steps = []
    action_masks = []

    for position in range(max_length - 1):
        logits, states = generator.step(current, states, training=training)
        logits = logits / max(float(temperature), 1e-3)
        logits = _masked_logits(logits, [PAD_ID, start_id, oov_id])

        # Évite la répétition immédiate du token précédent (ex. ``i i`` ou
        # ``have have``) sans modifier l'architecture ni post-traiter le texte.
        previous_ids = tf.squeeze(current, axis=1)
        repeat_mask = (
            tf.one_hot(
                previous_ids,
                depth=tf.shape(logits)[1],
                dtype=logits.dtype,
            )
            * tf.cast(-1e9, logits.dtype)
        )
        logits = logits + repeat_mask

        # Évite les phrases d'un ou deux mots uniquement.
        if position < 3:
            logits = _masked_logits(logits, [end_id])

        sampled = tf.random.categorical(logits, 1, dtype=tf.int32)[:, 0]
        sampled = tf.where(active > 0, sampled, tf.zeros_like(sampled))

        if return_log_probs:
            log_probs = tf.nn.log_softmax(logits, axis=1)
            selected = tf.gather(log_probs, sampled, batch_dims=1)
            log_prob_steps.append(selected * active)
            action_masks.append(active)

        sequences.append(sampled)
        newly_ended = tf.cast(tf.equal(sampled, end_id), tf.float32)
        active = active * (1.0 - newly_ended)
        current = sampled[:, tf.newaxis]

    sequence_tensor = tf.stack(sequences, axis=1)
    if not return_log_probs:
        return sequence_tensor, None, None

    return (
        sequence_tensor,
        tf.stack(log_prob_steps, axis=1),
        tf.stack(action_masks, axis=1),
    )


def pretrain_generator(
    generator: SeqGenerator,
    sequences: np.ndarray,
) -> list[float]:
    """Pré-entraînement MLE/teacher forcing du générateur."""
    inputs = sequences[:, :-1]
    targets = sequences[:, 1:]
    weights = (targets != PAD_ID).astype("float32")
    generator.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=SEQGAN_GENERATOR_LR),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    )
    history = generator.fit(
        inputs,
        targets,
        sample_weight=weights,
        batch_size=SEQGAN_BATCH_SIZE,
        epochs=SEQGAN_PRETRAIN_EPOCHS,
        verbose=2,
    )
    return [float(value) for value in history.history["loss"]]


def pretrain_discriminator(
    discriminator: SeqDiscriminator,
    generator: SeqGenerator,
    real_sequences: np.ndarray,
    start_id: int,
    end_id: int,
    oov_id: int,
) -> list[float]:
    """Pré-entraînement du discriminateur sur vrais et faux avis."""
    fake_sequences, _, _ = sample_sequences(
        generator,
        len(real_sequences),
        start_id,
        end_id,
        oov_id,
        SEQGAN_MAX_SEQUENCE_LENGTH,
        SEQGAN_TEMPERATURE,
        training=False,
    )
    x_data = np.concatenate([real_sequences, fake_sequences.numpy()], axis=0)
    y_data = np.concatenate(
        [np.ones(len(real_sequences)), np.zeros(len(real_sequences))], axis=0
    ).astype("float32")
    rng = np.random.default_rng(RANDOM_SEED)
    order = rng.permutation(len(x_data))
    x_data = x_data[order]
    y_data = y_data[order]

    discriminator.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=SEQGAN_DISCRIMINATOR_LR),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=["accuracy"],
    )
    history = discriminator.fit(
        x_data,
        y_data,
        batch_size=SEQGAN_BATCH_SIZE,
        epochs=SEQGAN_DISCRIMINATOR_PRETRAIN_EPOCHS,
        verbose=2,
    )
    return [float(value) for value in history.history["loss"]]


def adversarial_train(
    generator: SeqGenerator,
    discriminator: SeqDiscriminator,
    real_sequences: np.ndarray,
    start_id: int,
    end_id: int,
    oov_id: int,
    id_to_word: dict[int, str],
) -> dict:
    """Entraîne le générateur par REINFORCE avec récompense du discriminateur."""
    generator_optimizer = tf.keras.optimizers.Adam(learning_rate=SEQGAN_GENERATOR_LR * 0.5)
    discriminator_optimizer = tf.keras.optimizers.Adam(
        learning_rate=SEQGAN_DISCRIMINATOR_LR
    )
    bce = tf.keras.losses.BinaryCrossentropy()

    dataset = (
        tf.data.Dataset.from_tensor_slices(real_sequences)
        .shuffle(len(real_sequences), seed=RANDOM_SEED, reshuffle_each_iteration=True)
        .batch(SEQGAN_BATCH_SIZE, drop_remainder=False)
    )

    generator_losses: list[float] = []
    discriminator_losses: list[float] = []
    rewards_history: list[float] = []
    snapshots: list[dict] = []

    for epoch in range(SEQGAN_ADVERSARIAL_EPOCHS):
        epoch_generator_losses = []
        epoch_discriminator_losses = []
        epoch_rewards = []

        for real_batch in dataset:
            batch_size = tf.shape(real_batch)[0]

            # Générateur : le discriminateur fournit une récompense sur la phrase complète.
            with tf.GradientTape() as generator_tape:
                fake_batch, log_probs, action_masks = sample_sequences(
                    generator,
                    batch_size,
                    start_id,
                    end_id,
                    oov_id,
                    SEQGAN_MAX_SEQUENCE_LENGTH,
                    SEQGAN_TEMPERATURE,
                    training=True,
                    return_log_probs=True,
                )
                rewards = tf.stop_gradient(
                    tf.squeeze(discriminator(fake_batch, training=False), axis=1)
                )
                lengths = tf.reduce_sum(action_masks, axis=1) + 1e-6
                sequence_log_probability = tf.reduce_sum(log_probs, axis=1) / lengths
                # Baseline fixe 0.5 : récompense > 0.5 renforce les choix, sinon les décourage.
                advantages = rewards - 0.5
                generator_loss = -tf.reduce_mean(
                    advantages * sequence_log_probability
                )

            generator_gradients = generator_tape.gradient(
                generator_loss, generator.trainable_variables
            )
            generator_optimizer.apply_gradients(
                zip(generator_gradients, generator.trainable_variables)
            )

            # Discriminateur : distingue le mini-batch réel d'un nouveau mini-batch synthétique.
            fake_for_discriminator, _, _ = sample_sequences(
                generator,
                batch_size,
                start_id,
                end_id,
                oov_id,
                SEQGAN_MAX_SEQUENCE_LENGTH,
                SEQGAN_TEMPERATURE,
                training=False,
            )
            with tf.GradientTape() as discriminator_tape:
                real_scores = discriminator(real_batch, training=True)
                fake_scores = discriminator(fake_for_discriminator, training=True)
                real_loss = bce(tf.ones_like(real_scores) * 0.9, real_scores)
                fake_loss = bce(tf.zeros_like(fake_scores), fake_scores)
                discriminator_loss = real_loss + fake_loss

            discriminator_gradients = discriminator_tape.gradient(
                discriminator_loss, discriminator.trainable_variables
            )
            discriminator_optimizer.apply_gradients(
                zip(discriminator_gradients, discriminator.trainable_variables)
            )

            epoch_generator_losses.append(float(generator_loss.numpy()))
            epoch_discriminator_losses.append(float(discriminator_loss.numpy()))
            epoch_rewards.append(float(tf.reduce_mean(rewards).numpy()))

        generator_losses.append(float(np.mean(epoch_generator_losses)))
        discriminator_losses.append(float(np.mean(epoch_discriminator_losses)))
        rewards_history.append(float(np.mean(epoch_rewards)))
        LOGGER.info(
            "SeqGAN adversarial %s/%s | generator=%.4f | discriminator=%.4f | reward=%.4f",
            epoch + 1,
            SEQGAN_ADVERSARIAL_EPOCHS,
            generator_losses[-1],
            discriminator_losses[-1],
            rewards_history[-1],
        )

        if (epoch + 1) % SEQGAN_SAMPLE_EVERY == 0 or epoch == SEQGAN_ADVERSARIAL_EPOCHS - 1:
            sample_batch, _, _ = sample_sequences(
                generator,
                5,
                start_id,
                end_id,
                oov_id,
                SEQGAN_MAX_SEQUENCE_LENGTH,
                SEQGAN_TEMPERATURE,
                training=False,
            )
            snapshots.append(
                {
                    "epoch": epoch + 1,
                    "samples": [
                        decode_sequence(row, id_to_word)
                        for row in sample_batch.numpy()
                    ],
                }
            )

    return {
        "generator_losses": generator_losses,
        "discriminator_losses": discriminator_losses,
        "mean_rewards": rewards_history,
        "snapshots": snapshots,
    }


def _write_samples(path: Path, texts: list[str]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for index, text in enumerate(texts, 1):
            file.write(f"{index:02d}. {text}\n")


def main() -> None:
    tf.keras.utils.set_random_seed(RANDOM_SEED)
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    paths = prepare_datasets()
    train_df = pd.read_parquet(paths["train"])
    if len(train_df) > SEQGAN_MAX_REVIEWS:
        train_df = train_df.sample(SEQGAN_MAX_REVIEWS, random_state=RANDOM_SEED)

    # Pour le SeqGAN uniquement, on repart du texte original afin de conserver
    # la ponctuation nécessaire au découpage en vraies phrases. Le pipeline
    # principal de sentiment et ses fichiers ``review_clean`` ne sont pas modifiés.
    source_reviews = train_df["review"].astype(str).tolist()
    source_drug_names = train_df["drugName"].astype(str).tolist()
    max_content_tokens = max(SEQGAN_MAX_SEQUENCE_LENGTH - 2, 1)
    corpus_filter_stats = summarize_corpus_filter(
        source_reviews,
        min_tokens=SEQGAN_MIN_SENTENCE_TOKENS,
        max_tokens=max_content_tokens,
        drug_names=source_drug_names,
    )
    real_texts = build_seqgan_corpus(
        source_reviews,
        min_tokens=SEQGAN_MIN_SENTENCE_TOKENS,
        max_tokens=max_content_tokens,
        drug_names=source_drug_names,
        focused_only=True,
    )
    if not real_texts:
        raise ValueError(
            "Aucune phrase courte disponible pour SeqGAN. "
            "Augmentez SEQGAN_MAX_SEQUENCE_LENGTH ou SEQGAN_MAX_REVIEWS."
        )

    word_to_id, id_to_word = build_vocabulary(real_texts, SEQGAN_VOCAB_SIZE)
    sequences = encode_texts(
        real_texts,
        word_to_id,
        SEQGAN_MAX_SEQUENCE_LENGTH,
    )
    start_id, end_id, oov_id = START_ID, END_ID, OOV_ID
    vocab_size = len(word_to_id)

    generator = SeqGenerator(vocab_size, SEQGAN_EMBEDDING_DIM, SEQGAN_HIDDEN_DIM)
    discriminator = SeqDiscriminator(vocab_size, SEQGAN_EMBEDDING_DIM, SEQGAN_HIDDEN_DIM)

    LOGGER.info(
        "SeqGAN V4 | source_reviews=%s | candidates=%s | focused=%s | vocab=%s | longueur=%s",
        len(source_reviews),
        corpus_filter_stats["candidate_sentences"],
        len(real_texts),
        vocab_size,
        SEQGAN_MAX_SEQUENCE_LENGTH,
    )

    mle_losses = pretrain_generator(generator, sequences)
    discriminator_pretrain_losses = pretrain_discriminator(
        discriminator,
        generator,
        sequences,
        start_id,
        end_id,
        oov_id,
    )
    adversarial = adversarial_train(
        generator,
        discriminator,
        sequences,
        start_id,
        end_id,
        oov_id,
        id_to_word,
    )

    final_sequences, _, _ = sample_sequences(
        generator,
        SEQGAN_SAMPLES,
        start_id,
        end_id,
        oov_id,
        SEQGAN_MAX_SEQUENCE_LENGTH,
        SEQGAN_TEMPERATURE,
        training=False,
    )
    generated_texts = [
        decode_sequence(row, id_to_word)
        for row in final_sequences.numpy()
    ]
    quality = compute_sequence_quality(generated_texts, real_texts)
    realism_scores = discriminator(final_sequences, training=False).numpy().reshape(-1)
    quality["mean_discriminator_realism_score"] = float(np.mean(realism_scores))

    _write_samples(GENERATED_DIR / "seqgan_generated_reviews.txt", generated_texts)
    _write_samples(
        GENERATED_DIR / "seqgan_training_corpus_preview.txt",
        real_texts[: min(50, len(real_texts))],
    )
    (GENERATED_DIR / "seqgan_corpus_filter_stats.json").write_text(
        json.dumps(corpus_filter_stats, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (GENERATED_DIR / "seqgan_training_samples.json").write_text(
        json.dumps(adversarial["snapshots"], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    vocabulary_payload = {
        "word_to_id": word_to_id,
        "id_to_word": {str(index): word for index, word in id_to_word.items()},
    }
    (GENERATED_DIR / "seqgan_vocabulary.json").write_text(
        json.dumps(vocabulary_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Les poids sauvegardés suffisent pour l'inférence et évitent les
    # contraintes de sérialisation d'une classe Keras personnalisée.
    generator.save_weights(MODEL_DIR / "seqgan_generator.weights.h5")
    discriminator.save_weights(MODEL_DIR / "seqgan_discriminator.weights.h5")

    metadata = {
        "experiment": "SeqGAN-inspired adversarial generation for short drug-review fragments",
        "purpose": "Adversarial text-generation experiment; not used by the application",
        "training_reviews": len(source_reviews),
        "training_sentences": len(real_texts),
        "sentence_preprocessing": {
            "source": "raw train reviews only",
            "contractions_expanded": True,
            "sentence_and_clause_split": True,
            "focused_medication_diabetes_filter": True,
            "filter_stats": corpus_filter_stats,
            "min_content_tokens": SEQGAN_MIN_SENTENCE_TOKENS,
            "max_content_tokens": max_content_tokens,
            "single_character_tokens": ["a", "i"],
            "immediate_token_repetition_blocked_during_sampling": True,
            "arbitrary_truncation_of_long_sentences": False,
        },
        "vocabulary_size": int(vocab_size),
        "max_sequence_length": SEQGAN_MAX_SEQUENCE_LENGTH,
        "temperature": SEQGAN_TEMPERATURE,
        "architecture": {
            "generator": "Embedding -> LSTM -> Dense vocabulary logits",
            "discriminator": "Embedding -> LSTM -> Dropout -> sigmoid",
        },
        "training": {
            "generator_pretrain_epochs": SEQGAN_PRETRAIN_EPOCHS,
            "discriminator_pretrain_epochs": SEQGAN_DISCRIMINATOR_PRETRAIN_EPOCHS,
            "adversarial_epochs": SEQGAN_ADVERSARIAL_EPOCHS,
            "generator_mle_losses": mle_losses,
            "discriminator_pretrain_losses": discriminator_pretrain_losses,
            "adversarial_generator_losses": adversarial["generator_losses"],
            "adversarial_discriminator_losses": adversarial["discriminator_losses"],
            "mean_discriminator_rewards": adversarial["mean_rewards"],
        },
        "seqgan_simplification": (
            "Policy gradient uses the discriminator reward on the complete generated "
            "sequence. Full Monte-Carlo rollouts for every intermediate token from the "
            "original SeqGAN paper are intentionally omitted to keep the "
            "implementation understandable and computationally reasonable."
        ),
        "quality": quality,
        "decision_rule": (
            "Generated reviews are never injected automatically into the sentiment train set. "
            "Human inspection remains mandatory; the BERT augmentation experiment is used "
            "separately when synthetic text quality is needed for model improvement."
        ),
    }
    (GENERATED_DIR / "seqgan_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    fig, ax_left = plt.subplots(figsize=(8, 4.5))
    ax_left.plot(adversarial["generator_losses"], label="generator policy loss")
    ax_left.plot(adversarial["discriminator_losses"], label="discriminator loss")
    ax_left.set_xlabel("Adversarial epoch")
    ax_left.set_ylabel("Loss")
    ax_left.legend(loc="upper left")
    ax_right = ax_left.twinx()
    ax_right.plot(adversarial["mean_rewards"], linestyle="--", label="mean reward")
    ax_right.set_ylabel("Discriminator reward")
    ax_right.legend(loc="upper right")
    plt.title("GAN séquentiel inspiré de SeqGAN — entraînement adversarial")
    fig.tight_layout()
    fig.savefig(GENERATED_DIR / "seqgan_training.png", dpi=150)
    plt.close(fig)

    LOGGER.info("SeqGAN terminé | qualité=%s", quality)


if __name__ == "__main__":
    main()
