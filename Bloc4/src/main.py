"""Pipeline principal du Bloc 4 : sentiment avec TF-IDF + réseau Dense."""

from __future__ import annotations

import json

import pandas as pd

from config import FIGURES_DIR, METRICS_DIR, OUTPUT_DIR
from src.data import prepare_datasets
from src.tfidf_dense import train_tfidf_dense
from utils.logger import get_logger
from utils.plots import save_rating_distribution

LOGGER = get_logger(__name__)


def run_pipeline() -> None:
    LOGGER.info("Bloc 4 | Analyse de sentiment des avis médicaments liés au diabète")
    paths = prepare_datasets()
    train_df = pd.read_parquet(paths["train"])
    val_df = pd.read_parquet(paths["validation"])
    test_df = pd.read_parquet(paths["test"])
    full_df = pd.read_parquet(paths["full"])

    save_rating_distribution(full_df, FIGURES_DIR / "rating_distribution.png")

    result = train_tfidf_dense(train_df, val_df, test_df)
    validation_metrics = result["validation_metrics"]
    test_metrics = result["test_metrics"]

    metadata = {
        "model_name": "tfidf_dense",
        "input": "review_clean",
        "target": "sentiment",
        "target_rule": {
            "negative": "rating 1 to 4",
            "excluded": "rating 5 to 6",
            "positive": "rating 7 to 10",
        },
        "train_rows": len(train_df),
        "validation_rows": len(val_df),
        "test_rows": len(test_df),
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "usage": "Sentiment expressed in a review; not clinical drug effectiveness.",
    }
    with (METRICS_DIR / "sentiment_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)

    report = f"""# Synthèse du Bloc 4

## Dataset

- Train : {len(train_df)} reviews
- Validation : {len(val_df)} reviews
- Test : {len(test_df)} reviews
- Le texte de la review est la seule entrée du modèle.
- Le `rating` sert uniquement à construire la cible et n'est jamais une feature.

## Modèle Deep Learning — TF-IDF + Dense

Le texte est nettoyé puis transformé avec TF-IDF. La matrice obtenue est donnée à un réseau neuronal Dense TensorFlow/Keras.

### Validation

- F1 : {validation_metrics['f1']:.3f}
- ROC-AUC : {validation_metrics['roc_auc']:.3f}

### Test final

- Accuracy : {test_metrics['accuracy']:.3f}
- Precision : {test_metrics['precision']:.3f}
- Recall : {test_metrics['recall']:.3f}
- F1 : {test_metrics['f1']:.3f}
- ROC-AUC : {test_metrics['roc_auc']:.3f}

Le jeu de validation sert au suivi de l'entraînement et le jeu de test reste réservé à l'évaluation finale.

## Modèle pré-entraîné

L'expérience DistilBERT est séparée dans `src/pretrained.py`. Elle évalue un réseau pré-entraîné sans modifier le modèle utilisé par l'application.

## Génération adversariale — SeqGAN

Le GAN séquentiel inspiré de SeqGAN est séparé dans `src/seqgan.py`. Il génère des fragments mot-à-mot avec un générateur LSTM entraîné par policy gradient à partir de la récompense d'un discriminateur. Il constitue l'expérience de génération adversariale du projet. Les textes synthétiques ne sont jamais ajoutés automatiquement au train : leur qualité doit être inspectée humainement, et l'exécution finale documentée dans `data/outputs/generated/seqgan_quality_assessment.md` conclut qu'ils ne sont pas retenus pour la data augmentation.

## Expérience complémentaire — augmentation BERT

`src/bert_augmentation.py` génère des variantes locales par masked language modeling puis, si demandé, compare le même TF-IDF + Dense avant/après augmentation. Cette expérience reste indépendante du SeqGAN et n'écrase pas le modèle utilisé par l'application.

## Positionnement

Le résultat mesure le sentiment exprimé dans un avis utilisateur. Il ne mesure pas l'efficacité clinique d'un médicament et ne constitue pas une recommandation thérapeutique.
"""
    (OUTPUT_DIR / "rapport_synthese.md").write_text(report, encoding="utf-8")
    LOGGER.info("Pipeline principal terminé")


def main() -> None:
    run_pipeline()


if __name__ == "__main__":
    main()
