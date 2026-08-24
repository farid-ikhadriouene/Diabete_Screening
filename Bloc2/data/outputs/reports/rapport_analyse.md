# Rapport d'analyse du Bloc 2

## Objectif

Décrire les répondants BRFSS 2023, comparer simplement les profils avec et sans diabète déclaré, étudier les relations entre plusieurs variables, puis reproduire des agrégations avec Spark. Ces résultats servent à comprendre les données avant la modélisation du Bloc 3.

## Données analysées

- Nombre de lignes : 418,278
- Nombre de colonnes : 16
- Prévalence non pondérée : 14.29%
- Prévalence pondérée : 12.52%

## Analyse descriptive

Les variables numériques sont résumées avec la moyenne, la moyenne pondérée, la médiane et l'écart-type. Les variables catégorielles sont décrites avec des effectifs et des pourcentages.

## Tests statistiques simples

Pour les variables numériques, le test t de Welch compare les moyennes des deux groupes. Pour les variables catégorielles, le test du Chi-deux recherche une association avec le diabète déclaré.

### Variables numériques

- Indice de masse corporelle : moyenne sans diabète déclaré = 27.86, moyenne avec diabète déclaré = 31.59, p < 0,001.
- Jours de mauvaise santé mentale : moyenne sans diabète déclaré = 4.22, moyenne avec diabète déclaré = 4.92, p < 0,001.
- Jours de mauvaise santé physique : moyenne sans diabète déclaré = 3.86, moyenne avec diabète déclaré = 7.92, p < 0,001.

### Variables catégorielles

- État de santé général : Chi-deux, p < 0,001.
- Tranche d'âge : Chi-deux, p < 0,001.
- Niveau d'éducation : Chi-deux, p < 0,001.
- Tranche de revenu : Chi-deux, p < 0,001.
- Inactivité physique : Chi-deux, p < 0,001.

Une p-value inférieure à 0,05 signale une différence ou une association statistiquement significative dans cette analyse. Elle ne mesure pas une causalité et ne remplace pas l'interprétation métier.

## Relations entre plusieurs variables

Une matrice de corrélation de Spearman permet de visualiser les relations entre plusieurs variables numériques ou ordinales.

- Jours de mauvaise santé physique / État de santé général : rho = 0.436.
- Niveau d'éducation / Tranche de revenu : rho = 0.434.
- Tranche d'âge / Hypertension déclarée : rho = 0.380.
- État de santé général / Tranche de revenu : rho = -0.319.
- Jours de mauvaise santé mentale / Jours de mauvaise santé physique : rho = 0.315.

## Traitement distribué avec Spark

- Version Spark : 3.5.7
- Master : spark://spark-master:7077
- Nombre de lignes : 418,278
- Partitions : 8
- Durée de l'étape Spark : 15.131 secondes

Spark réalise des comptages et des agrégations sur le cluster Docker. Sur ce volume de données, Pandas pourrait suffire sur une seule machine ; Spark est conservé pour disposer d'un pipeline capable de répartir le calcul et de monter en charge.

## Visualisations

Le Bloc 2 produit des graphiques simples : prévalence, distribution de l'IMC, boxplot de l'IMC selon la cible, matrice de corrélation de Spearman et graphique Plotly interactif.

## Implications pour le projet et recommandations de restitution

- **Communiquer la prévalence pondérée (12.52%)** pour décrire la population, tout en conservant la prévalence non pondérée (14.29%) pour documenter le jeu effectivement modélisé. Les deux valeurs répondent à des usages différents et ne doivent pas être confondues.
- **Prioriser l'explicabilité des variables associées au diabète déclaré**, notamment l'IMC, la santé physique, l'âge, l'état de santé général et l'hypertension, lors du Bloc 3. Ces associations servent à orienter l'analyse des features mais ne prouvent pas de causalité.
- **Évaluer les performances du modèle par sous-groupes** (par exemple tranches d'âge et niveaux d'état de santé) avant toute interprétation opérationnelle, afin de vérifier qu'un score global ne masque pas des écarts importants.
- **Présenter le résultat final comme un outil d'orientation vers un dépistage**, et non comme un diagnostic médical ou une recommandation thérapeutique.

## Limites

- L'enquête est transversale et déclarative.
- La cible correspond à un diabète déjà déclaré, pas à un diagnostic réalisé par l'application.
- Les poids d'enquête sont utilisés pour la description pondérée, mais les tests statistiques restent volontairement simples.
- Une association statistique ne démontre pas une relation de cause à effet.
