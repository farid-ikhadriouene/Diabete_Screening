# Synthèse du Bloc 4

## Dataset

- Train : 903 reviews
- Validation : 160 reviews
- Test : 673 reviews
- Le texte de la review est la seule entrée du modèle.
- Le `rating` sert uniquement à construire la cible et n'est jamais une feature.

## Modèle Deep Learning — TF-IDF + Dense

Le texte est nettoyé puis transformé avec TF-IDF. La matrice obtenue est donnée à un réseau neuronal Dense TensorFlow/Keras.

### Validation

- F1 : 0.887
- ROC-AUC : 0.910

### Test final

- Accuracy : 0.832
- Precision : 0.879
- Recall : 0.888
- F1 : 0.884
- ROC-AUC : 0.891

Le jeu de validation sert au suivi de l'entraînement et le jeu de test reste réservé à l'évaluation finale.

## Modèle pré-entraîné

L'expérience DistilBERT est séparée dans `src/pretrained.py`. Elle évalue un réseau pré-entraîné sans modifier le modèle utilisé par l'application.

## Génération adversariale — SeqGAN

Le GAN séquentiel inspiré de SeqGAN est séparé dans `src/seqgan.py`. Il génère des fragments mot-à-mot avec un générateur LSTM entraîné par policy gradient à partir de la récompense d'un discriminateur. Il constitue l'expérience de génération adversariale du projet. Les textes synthétiques ne sont jamais ajoutés automatiquement au train : leur qualité doit être inspectée humainement, et l'exécution finale documentée dans `data/outputs/generated/seqgan_quality_assessment.md` conclut qu'ils ne sont pas retenus pour la data augmentation.

## Expérience complémentaire — augmentation BERT

`src/bert_augmentation.py` génère des variantes locales par masked language modeling puis, si demandé, compare le même TF-IDF + Dense avant/après augmentation. Cette expérience reste indépendante du SeqGAN et n'écrase pas le modèle utilisé par l'application.

## Positionnement

Le résultat mesure le sentiment exprimé dans un avis utilisateur. Il ne mesure pas l'efficacité clinique d'un médicament et ne constitue pas une recommandation thérapeutique.
