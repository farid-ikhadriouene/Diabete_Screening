# Augmentation de texte avec DistilBERT

Les fichiers de ce dossier sont générés par :

```powershell
docker compose --profile bloc4-augmentation run --rm bloc4-augmentation
```

Le pipeline masque un mot non critique d'un avis réel, propose une substitution avec un masked language model puis, si `BERT_AUG_RETRAIN=true`, réentraîne le même classifieur TF-IDF + Dense pour comparer les performances sur le même test.

Artefacts possibles :

- `bert_augmented_reviews.csv` ;
- `bert_augmentation_examples.txt` ;
- `bert_augmentation_comparison.json` ;
- artefacts `tfidf_dense_bert_augmented*` si le réentraînement est activé.

Le modèle servi n'est jamais remplacé automatiquement par cette expérience.
