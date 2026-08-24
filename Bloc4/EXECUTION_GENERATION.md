# Exécution des expériences de génération — Bloc 4

## SeqGAN

```powershell
docker compose --profile bloc4-gan run --rm bloc4-gan
```

Paramètres principaux :

```env
SEQGAN_MAX_REVIEWS=900
SEQGAN_MIN_SENTENCE_TOKENS=5
SEQGAN_MAX_SEQUENCE_LENGTH=12
SEQGAN_VOCAB_SIZE=1000
SEQGAN_PRETRAIN_EPOCHS=30
SEQGAN_DISCRIMINATOR_PRETRAIN_EPOCHS=3
SEQGAN_ADVERSARIAL_EPOCHS=6
SEQGAN_TEMPERATURE=0.75
```

Le pipeline :

1. sélectionne les avis du train ;
2. normalise les contractions et extrait des unités linguistiques courtes ;
3. construit le vocabulaire et les séquences `<start> ... <end>` ;
4. pré-entraîne le générateur ;
5. pré-entraîne le discriminateur ;
6. exécute l'entraînement adversarial ;
7. génère les textes ;
8. calcule les métriques de diversité et de structure ;
9. demande une inspection humaine avant toute utilisation des sorties.

Artefacts principaux :

```text
Bloc4/data/outputs/generated/seqgan_generated_reviews.txt
Bloc4/data/outputs/generated/seqgan_metadata.json
Bloc4/data/outputs/generated/seqgan_quality_assessment.md
```

Les métriques automatiques sont des proxys. La qualité linguistique doit être vérifiée directement dans `seqgan_generated_reviews.txt`.

Les textes générés ne sont jamais injectés automatiquement dans le dataset de sentiment.

## Augmentation BERT

```powershell
docker compose --profile bloc4-augmentation run --rm bloc4-augmentation
```

Le résultat comparatif est enregistré dans :

```text
Bloc4/data/outputs/augmentation/bert_augmentation_comparison.json
```

L'expérience réentraîne, si configuré, le même modèle TF-IDF + Dense sur `train + variantes` puis compare les métriques sur le même jeu de test. Elle ne remplace jamais automatiquement le modèle servi.
