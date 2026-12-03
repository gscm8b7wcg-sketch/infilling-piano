# Infilling Piano

Cet outil permet au compositeur de régénérer des mesures au sein d'une partition de piano. À partir d'une pièce pour piano (en MIDI) et d'une zone à reconstruire (une ou deux mesures), il propose plusieurs versions de cette zone, en tenant compte à la fois du préfixe (ce qui précède la zone) et du suffixe (ce qui la suit). Le compositeur écoute, compare et choisit ; l'outil ne compose pas à sa place.

Le détail des choix, des mesures et des résultats se trouve dans le [rapport technique](rapport/README.md), afin de garder ce README aussi concis que possible.

## 1. Objectif

Mon objectif était de savoir si un petit modèle, entraîné sur un ordinateur portable avec quelques centaines de partitions de piano, peut proposer des variantes d'une zone (une ou deux mesures) qui soient à la fois **variées, cohérentes avec leur contexte et orientables** par le compositeur. Chacun de ces trois mots se mesure :
- variées : les variantes d'une même zone diffèrent entre elles ;
- cohérentes : leur rythme et leurs dissonances ressemblent à ceux de la pièce ;
- orientables : une consigne du compositeur est respectée.

![Original](rapport/figures/exemple_original.png)
![Mesure générée](rapport/figures/exemple_genere.png)
*Fugue BWV 883 de Bach, mesures 26 à 29 : l'original, puis la même fenêtre dont la mesure 27 (en bleu) a été générée par le modèle. Exemple choisi parmi les meilleures variantes.*

## 2. Données et représentation

Le projet a d'abord utilisé MAESTRO, mais ses enregistrements MIDI n'indiquent ni les temps ni les mesures. Le modèle apprend donc sur les 225 partitions de piano d'[ASAP](https://github.com/fosfrancesco/asap-dataset), de Bach à Rachmaninov, qui annotent les temps et les mesures. Chaque partition devient une grille `[2, 88, T]` : 88 touches, une colonne par douzième de temps (de quoi écrire à la fois les doubles croches et les triolets), et deux calques, l'un pour l'attaque des notes, l'autre pour leur tenue. Le modèle voit des fenêtres de quatre mesures (192 colonnes), dont une ou deux sont cachées. Les pièces sont séparées en 165 pour l'apprentissage, 21 pour la validation et 39 pour le test, sans qu'aucune pièce apparaisse dans deux groupes. → [Rapport, partie 1](rapport/README.md#1-données-et-représentation)

## 3. Le modèle

Le modèle est un **encodeur transformer, entraîné par masquage**, sur le même principe que BERT pour le texte : on efface une partie de la fenêtre, et il apprend à reconstruire ce qui manque. Il n'a ni décodeur ni masque causal : chaque instant de la fenêtre peut regarder tous les autres, avant comme après la zone. C'est ce qui le distingue d'un modèle autorégressif, qui écrit de gauche à droite et ne pourrait pas tenir compte du suffixe.

Le modèle lit la fenêtre colonne par colonne. Pour chaque colonne, il reçoit l'état des 88 touches (attaque et tenue), effacé dans la zone cachée, quelques repères (colonne cachée ou non, début de mesure, début de temps) et les notes que le compositeur a éventuellement imposées. Ces informations sont projetées dans un espace de 192 dimensions, auquel s'ajoute la position de la colonne dans la fenêtre. Quatre couches d'attention, à quatre têtes chacune, permettent ensuite à chaque colonne d'aller chercher l'information utile ailleurs dans la fenêtre, par exemple le même temps dans la mesure précédente. En sortie, le modèle donne pour chaque touche et chaque colonne la probabilité d'une attaque et d'une tenue.

À l'entraînement, chaque exemple reçoit un nouveau masque (une ou deux mesures, entièrement ou partiellement cachées) et une transposition aléatoire de ± 6 demi-tons, qui multiplie les exemples ; la perte (entropie croisée) ne porte que sur les cases cachées. Le modèle compte 1,9 million de paramètres et s'entraîne en 1 h 25 sur la puce M1 d'un Mac.

Un premier réseau, un GRU bidirectionnel, devait résumer tout le contexte dans sa mémoire. Le transformer, qui regarde directement chaque instant de la fenêtre, se sert davantage du préfixe et du suffixe : le contexte retire 29 % de son erreur, contre 21,6 % pour le GRU entraîné dans les mêmes conditions. → [Rapport, partie 2](rapport/README.md#2-entraînement-et-performance-du-modèle)

## 4. Génération et contrôles

**Le tirage.** La zone est remplie colonne par colonne, dans un ordre aléatoire. À chaque colonne, le modèle relit toute la fenêtre, y compris ce qui vient d'être écrit, puis on tire au hasard selon ses probabilités : deux tirages donnent deux versions différentes. Les notes d'un même instant sont choisies une par une, en refusant celle qui frotterait à un demi-ton contre une note qui sonne déjà, ce qui fait passer ces dissonances de 15 % à 2 % des notes (6 % chez Bach). → [Rapport, partie 3](rapport/README.md#3-génération-de-mesures)

**Le conditionnement.** L'objectif n'est pas de générer une pièce à la place du compositeur : **tout repose sur le conditionnement**. Trois contrôles s'appliquent au tirage :
- imposer des notes (hauteur, instant, durée), respectées à 100 % ;
- choisir le nombre de notes de chaque mesure, tenu à moins d'une demi-note près ;
- reprendre le rythme d'une mesure du contexte, avant ou après la zone : le modèle ne choisit plus que les hauteurs. C'est le contrôle le plus efficace, car une mesure sur deux reprend exactement le rythme de sa voisine.

→ [Rapport, partie 4](rapport/README.md#4-contrôles-du-compositeur)

## 5. Résultats

Sur les 39 pièces de test, jamais vues, le modèle est comparé à deux méthodes naïves qui réussissent chacune une moitié de l'objectif : recopier la mesure voisine (cohérent, jamais nouveau) et tirer des notes au hasard (toujours différent, incohérent).
- **Le modèle est le seul à être à la fois varié et cohérent.** Avec le contrôle du rythme, il rejoint la cohérence rythmique de la recopie sans perdre sa variété : c'est le conditionnement qui rend les variantes cohérentes.
- Il généralise : il retire 43 % de l'erreur d'un modèle naïf sur ces pièces nouvelles, autant que sur celles qui ont servi à le régler.
- Ses variantes sont plus sages que l'original (2 % de frottements contre 6 %), et pour retrouver les notes exactes, la recopie fait mieux, sauf chez Bach.

→ [Rapport, partie 5](rapport/README.md#5-évaluation-sur-les-pièces-de-test)

## 6. Limites et perspectives

**Les données.** C'est la limite principale : la moitié des notes réellement écrites reçoivent du modèle moins de 7 % de chances. La piste la plus prometteuse est d'entraîner d'abord le modèle sur un corpus beaucoup plus large, puis de l'affiner sur ces partitions.

**La représentation.** Le modèle décide case par case : une noire, c'est une attaque et onze cases de tenue, sans garantie de les enchaîner correctement, d'où des notes répétées ou isolées. Il pourrait plutôt écrire des notes complètes, chacune décrite en une fois par sa hauteur, son début et sa durée, comme sur une partition.

**Le tirage et la diffusion.** Le modèle remplit la zone en une seule traversée, sans revenir sur ses choix. Comme les modèles de diffusion (DDPM), qui retirent le bruit petit à petit, on pourrait remplir, effacer une partie, réécrire, en effaçant de moins en moins, comme le fait Coconet pour les chorals de Bach. Le modèle sait déjà réécrire des cases effacées : ce tirage ne demanderait pas de nouvel entraînement, et relierait ce projet aux modèles de diffusion.

## Reproduire

Le projet tourne sur un Mac, sous macOS 14, avec Python 3.13 et PyTorch 2.14.1. Il ne faut pas installer PyTorch 2.15, dont le backend `mps` exige macOS 15.

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install "torch==2.14.1" && pip install -e .
git clone --depth 1 https://github.com/fosfrancesco/asap-dataset data/asap-dataset
python scripts/download_maestro.py      # métadonnées MAESTRO, pour séparer les pièces
python scripts/train.py --modele modele_transformer_ancrages.json      # environ 1 h 25
python scripts/evaluate.py                                             # environ 8 min
pip install -e ".[figures]" && python scripts/figures_readme.py   # partitions des figures (music21)
```

Le code réutilisable est dans `src/infilling/`, les réglages dans `configs/`, les résultats chiffrés dans `results/`, les tests dans `tests/`, et le rapport technique dans `rapport/`. Les notebooks `notebooks/01` à `09` suivent le projet étape par étape. Pour utiliser l'outil sur une partition, voir le [rapport, partie 6](rapport/README.md#6-utiliser-loutil-sur-une-partition).

Les données ASAP et MAESTRO sont sous licence CC BY-NC-SA 4.0. Elles ne sont pas redistribuées ici.

## Références

- F. Foscarin, A. McLeod, P. Rigaux, F. Jacquemard, M. Sakai. *ASAP: a dataset of aligned scores and performances for piano transcription.* ISMIR 2020.
- C. Hawthorne et al. *Enabling factorized piano music modeling and generation with the MAESTRO dataset.* ICLR 2019.
- J. Devlin, M.-W. Chang, K. Lee, K. Toutanova. *BERT: pre-training of deep bidirectional transformers for language understanding.* NAACL 2019.
- C.-Z. A. Huang, T. Cooijmans, A. Roberts, A. Courville, D. Eck. *Counterpoint by convolution.* ISMIR 2017.
- G. Hadjeres, L. Crestel. *The Piano Inpainting Application.* arXiv, 2021.
- J. Ho, A. Jain, P. Abbeel. *Denoising diffusion probabilistic models.* NeurIPS 2020.
- S. Rouard, R. San Roman, Y. Adi, A. Roebel. *MusicGen-Stem: multi-stem music generation and edition through autoregressive modeling.* ICASSP 2025.
- E. Picard. *Toward Controllable Music Editing tools: Non Causal Attention and Musical Control in Autoregressive Music Generation Models*, Sorbonne 2026.
