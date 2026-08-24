# Bloc 4 — Deep Learning et NLP sur avis médicaments

Ce bloc construit un classifieur de sentiment à partir d'avis Drugs.com liés au diabète, compare une approche TF-IDF + Dense à DistilBERT et contient deux expériences de génération / augmentation de texte.

## Dataset et cible

Le `rating` sert uniquement à construire la cible :

- 1 à 4 → négatif ;
- 5 et 6 → retirés ;
- 7 à 10 → positif.

Le modèle reçoit uniquement le texte nettoyé de l'avis.

## Modèle principal — TF-IDF + Dense

Le texte est transformé avec `TfidfVectorizer`, puis traité par un réseau Dense TensorFlow/Keras. `EarlyStopping` surveille `val_loss` et restaure les meilleurs poids.

Artefacts :

```text
data/outputs/models/tfidf_vectorizer.joblib
data/outputs/models/tfidf_dense.keras
data/outputs/metrics/tfidf_dense_metrics.json
```

## Modèle pré-entraîné — DistilBERT

`src/pretrained.py` fine-tune `distilbert-base-uncased` pour la classification binaire. Cette expérience reste séparée du modèle servi par l'application.

## Génération SeqGAN

`src/seqgan.py` implémente une architecture inspirée de SeqGAN :

- générateur LSTM mot-à-mot ;
- discriminateur LSTM réel/faux ;
- pré-entraînement du générateur ;
- pré-entraînement du discriminateur ;
- mise à jour du générateur par policy gradient / REINFORCE avec récompense finale du discriminateur.

L'implémentation n'effectue pas les Monte-Carlo rollouts à chaque position du papier original. Cette simplification réduit le coût d'entraînement et maintient une implémentation plus facile à exploiter.

La qualité est évaluée par des métriques de diversité et une inspection humaine. Les sorties actuelles apprennent le vocabulaire du domaine mais restent syntaxiquement insuffisantes ; elles ne sont donc pas ajoutées au dataset d'entraînement.

Commande :

```powershell
docker compose --profile bloc4-gan run --rm bloc4-gan
```

Sorties principales :

```text
data/outputs/generated/seqgan_generated_reviews.txt
data/outputs/generated/seqgan_metadata.json
data/outputs/generated/seqgan_quality_assessment.md
```

## Augmentation BERT

`src/bert_augmentation.py` masque un mot non critique puis utilise un masked language model DistilBERT pour proposer une substitution. Si le réentraînement est activé, le même classifieur TF-IDF + Dense est comparé avant et après augmentation sur le même jeu de test.

Le modèle de production n'est jamais remplacé automatiquement par cette expérience.

```powershell
docker compose --profile bloc4-augmentation run --rm bloc4-augmentation
```

## Commandes

```powershell
docker compose --profile bloc4 run --rm bloc4-training
docker compose --profile bloc4-pretrained run --rm bloc4-pretrained
docker compose --profile bloc4-gan run --rm bloc4-gan
docker compose --profile bloc4-augmentation run --rm bloc4-augmentation
```

## Limites

- petit corpus spécialisé pour la génération de texte ;
- SeqGAN expérimental, non utilisé pour enrichir le train ;
- DistilBERT fine-tuné sur une configuration volontairement légère ;
- le sentiment d'un avis ne mesure pas l'efficacité clinique d'un médicament.
