# Sorties SeqGAN

Ce dossier contient les sorties courantes de l'expérience de génération séquentielle :

- `seqgan_generated_reviews.txt` : textes générés ;
- `seqgan_metadata.json` : configuration et métriques ;
- `seqgan_quality_assessment.md` : décision d'utilisation basée sur les métriques et l'inspection humaine.

La génération actuelle apprend le vocabulaire du domaine, mais la syntaxe reste insuffisante pour promouvoir les textes comme données d'entraînement. Les sorties ne sont donc pas ajoutées automatiquement au dataset de sentiment.

Pour relancer :

```powershell
docker compose --profile bloc4-gan run --rm bloc4-gan
```
