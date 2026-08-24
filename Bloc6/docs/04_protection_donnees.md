# 04 — Protection des données et persistance

Ce document décrit le comportement technique de l'application. Il ne constitue pas un avis juridique.

## Données d'entraînement

Les datasets BRFSS et Drugs.com sont utilisés comme sources publiques de travail. Le projet ne manipule pas de dossier médical nominatif.

## Screening

Les valeurs envoyées à `POST /screening/predict` sont utilisées pour calculer une réponse et ne sont pas écrites dans le CSV applicatif ni dans PostgreSQL.

## Sentiment

`POST /sentiment/predict` analyse le texte sans le persister.

`POST /reviews` a un comportement différent : l'utilisateur demande explicitement l'ajout d'un avis. L'application écrit alors :

- horodatage UTC ;
- médicament ;
- texte de l'avis ;
- sentiment prédit ;
- probabilité positive.

Le stockage local est `Bloc5/data/outputs/reviews_drugs.csv`. Dans le Space, l'équivalent est `data/reviews_drugs.csv`.

## Limites du stockage actuel

Le fichier local du Space n'est pas une base durable et peut être réinitialisé. Il ne doit pas être utilisé comme stockage de données personnelles pour un service réel.

## Exigences pour une exploitation durable

- base légale et information utilisateur adaptées ;
- durée de conservation explicite ;
- stockage durable séparé du conteneur applicatif ;
- authentification et contrôle d'accès ;
- chiffrement et sauvegardes ;
- journalisation sans contenu sensible ;
- mécanismes de suppression / rectification lorsque requis ;
- revue de l'hébergement et des sous-traitants.

## Principe de minimisation

Le screening ne nécessite aucune persistance. Pour les reviews, une version durcie du produit devrait privilégier la minimisation, la modération et un stockage externe contrôlé.
