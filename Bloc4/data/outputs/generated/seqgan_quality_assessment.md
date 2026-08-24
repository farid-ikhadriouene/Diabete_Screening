# Évaluation de qualité SeqGAN

## Décision

Les textes synthétiques produits par le GAN séquentiel ne sont **pas utilisés pour enrichir le jeu d'entraînement** du classifieur de sentiment.

La décision combine les métriques automatiques et l'inspection humaine.

## Résultat observé

- 20/20 sorties non vides ;
- 20/20 sorties uniques ;
- `mode_collapse_warning = false` selon l'heuristique du pipeline ;
- longueur moyenne : `10,85` tokens ;
- diversité lexicale globale : `0,544` ;
- ratio moyen de plus longue répétition : `0,092` ;
- score moyen du discriminateur : `0,446`.

Le modèle apprend du vocabulaire du domaine (`insulin`, `trulicity`, `byetta`, `sugar`, `nausea`, `blood`, `medication`), mais la syntaxe reste trop irrégulière pour considérer les sorties comme de nouveaux avis fiables.

Exemples :

```text
no nausea my first take one off blood daily medication
after side effects imagine my so injection the injection sugar chose
sugar take continued any is any horrible ever increases of trulicity
also insulin common mg this are poor all no blood went
```

## Conséquence

Le SeqGAN reste une expérimentation de génération adversariale. Ses sorties ne sont pas promues en données d'entraînement.

L'expérience d'augmentation BERT est conservée séparément car elle produit des variantes plus cohérentes et un gain mesuré sur F1 / ROC-AUC. Le modèle servi reste néanmoins inchangé tant qu'une promotion explicite n'est pas décidée.
