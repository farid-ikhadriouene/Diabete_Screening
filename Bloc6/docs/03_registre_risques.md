# 03 — Registre des risques

| Risque | Impact | Prévention | Réponse |
|---|---|---|---|
| Source distante indisponible | ingestion bloquée | cache local et URL de secours | exécution hors ligne avec archive fournie |
| Incompatibilité Python / sklearn / TensorFlow | modèle non chargeable | versions figées et tests de build | reconstruire les artefacts avec le runtime cible |
| Saturation mémoire Spark / TensorFlow | job interrompu | échantillonnage et limites configurables | réduire batch / sample, relancer le job |
| Fuite de cible | métriques artificiellement élevées | revue des features, séparation cible/features | invalider le run et reconstruire le dataset |
| Surapprentissage | mauvaise généralisation | validation séparée et contrôle train/validation/test | régulariser / simplifier / retuner |
| Mauvaise interprétation médicale | usage inadapté | disclaimers et documentation | bloquer toute formulation diagnostique |
| Perte du CSV de reviews dans le Space | perte des ajouts utilisateurs | documenter le caractère éphémère | utiliser une base externe pour un service durable |
| Texte libre contenant des données sensibles | risque confidentialité | avertissement utilisateur, minimisation | stockage externe sécurisé ou suppression de la fonctionnalité |
| SeqGAN de faible qualité | données synthétiques nuisibles | métriques + inspection humaine | ne pas injecter les sorties dans le train |

Les risques sont revus lors des changements d'architecture, de modèle ou de déploiement.
