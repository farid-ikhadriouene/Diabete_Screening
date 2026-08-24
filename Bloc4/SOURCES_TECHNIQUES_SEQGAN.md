# Source technique — SeqGAN

Référence primaire utilisée pour comprendre l'approche :

- Lantao Yu, Weinan Zhang, Jun Wang, Yong Yu, **SeqGAN: Sequence Generative Adversarial Nets with Policy Gradient**, AAAI 2017, arXiv:1609.05473.

Le papier traite le générateur comme une politique stochastique et utilise le score du discriminateur comme récompense. Le SeqGAN original propage également des récompenses vers les états intermédiaires au moyen de recherches / rollouts Monte-Carlo.

## Adaptation retenue dans ce projet

`src/seqgan.py` est volontairement une **version inspirée de SeqGAN, adaptée aux contraintes de calcul du projet** :

- génération discrète mot-à-mot ;
- générateur LSTM pré-entraîné par maximum de vraisemblance / teacher forcing ;
- discriminateur réel / faux ;
- mise à jour du générateur par policy gradient / REINFORCE ;
- récompense calculée sur la séquence complète ;
- pas de Monte-Carlo rollouts à chaque position.

Cette différence avec le papier original est explicite afin de ne pas présenter l'implémentation comme une reproduction exacte de l'algorithme de recherche.

## Prétraitement linguistique retenu pour la version finale

L'architecture adversariale n'est pas complexifiée. Après les essais V1/V2, le
principal levier retenu est la qualité des séquences d'apprentissage :

- les contractions anglaises fréquentes sont développées avant tokenisation ;
- le GAN apprend sur les avis du **train uniquement** ;
- la ponctuation de l'avis brut sert à extraire de vraies phrases / propositions ;
- seules les unités courtes compatibles avec la longueur du modèle sont gardées ;
- les phrases longues ne sont pas arbitrairement tronquées ;
- les artefacts d'un seul caractère sont supprimés sauf `i` et `a` ;
- `<start>` et `<end>` permettent au générateur d'apprendre le début et la fin ;
- la répétition immédiate du même token est bloquée à l'échantillonnage.

Cette étape vise à améliorer la qualité linguistique sans introduire une
architecture GAN plus avancée et plus coûteuse à maintenir.
