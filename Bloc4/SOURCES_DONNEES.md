# Sources de données — Bloc 4

## Dataset principal

**UCI ML Drug Review Dataset / Drugs.com**

- UCI Machine Learning Repository : `https://archive.ics.uci.edu/dataset/462/drug+review+dataset+drugs+com`
- Miroir Kaggle utilisé par le pipeline : `https://www.kaggle.com/datasets/jessicali9530/kuc-hackathon-winter-2018`

Le dataset contient notamment le nom du médicament, la condition associée, une review textuelle, une note sur 10, une date et un compteur d'utilité.

Le projet utilise ces données pour entraîner et évaluer les modèles NLP décrits dans ce bloc. Le classement produit mesure un **sentiment exprimé dans les avis** ; il ne mesure pas l'efficacité clinique et ne constitue pas une recommandation thérapeutique.

## Conservation dans le Data Lake

La source est conservée dans MinIO avant toute transformation :

```text
raw/drug_reviews/archives/drug_reviews.zip
raw/drug_reviews/extracted/drugsComTrain_raw.csv
raw/drug_reviews/extracted/drugsComTest_raw.csv
raw/drug_reviews/metadata/source_manifest.json
```

Le manifeste indique la méthode de récupération réellement utilisée par le pipeline.

## Publication associée

Felix Gräßer, Surya Kallumadi, Hagen Malberg, Sebastian Zaunseder (2018), *Aspect-Based Sentiment Analysis of Drug Reviews Applying Cross-Domain and Cross-Data Learning*, International Conference on Digital Health.
