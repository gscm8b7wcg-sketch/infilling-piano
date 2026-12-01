# Infilling Piano

Cet outil permet au compositeur de régénérer des mesures au sein d'une partition de piano. À partir d'une pièce pour piano (en MIDI) et d'une zone à reconstruire (une ou deux mesures), il propose plusieurs versions de cette zone, en tenant compte à la fois du préfixe (ce qui précède la zone) et du suffixe (ce qui la suit). Le compositeur écoute, compare et choisit ; l'outil ne compose pas à sa place.

## 1. Objectif

Mon objectif était de savoir si un petit modèle, entraîné sur un ordinateur portable avec quelques centaines de partitions, peut proposer des variantes d'une zone qui soient à la fois **variées, cohérentes avec leur contexte et orientables** par le compositeur. Chacun de ces trois mots se mesure :
- variées : les variantes d'une même zone diffèrent entre elles ;
- cohérentes : leur rythme et leurs dissonances ressemblent à ceux de la pièce ;
- orientables : une consigne du compositeur est respectée.

L'évaluation finale compare le modèle à deux méthodes naïves, sur des pièces qu'il n'a jamais vues.

## 2. Données et représentation

**Base de données.** Le projet a commencé avec [MAESTRO](https://magenta.tensorflow.org/datasets/maestro), environ 1 200 interprétations de piano enregistrées en MIDI. Mais ces fichiers ne contiennent ni barres de mesure ni temps : une consigne comme « régénère la mesure 5 » y devenait difficile à mettre en place. J'ai donc choisi [ASAP](https://github.com/fosfrancesco/asap-dataset), qui aligne 225 partitions de piano, de Bach à Rachmaninov, avec leurs temps et leurs mesures annotés.

**Partitions plutôt qu'interprétations.** ASAP propose pour chaque pièce la partition et plusieurs interprétations jouées. Une fois placées sur la grille décrite ci-dessous, les notes des partitions tombent juste dans 93 % des cas ; celles des interprétations s'en écartent souvent, à cause du jeu du pianiste (rubato, décalages). L'objectif étant un outil de composition, j'ai gardé les partitions.

**La grille.** Chaque partition devient une grille où chaque ligne représente une des 88 touches du piano, et chaque colonne la plus petite durée retenue. Avec 4 colonnes par temps, les triolets et les mesures ternaires tombaient mal : seules 74 % des notes étaient exactes. Avec 12 colonnes, on a à la fois les doubles croches et les triolets, et 93 % des notes tombent juste ; passer à 24 n'ajoutait que les triples croches (96 %), pour un calcul deux fois plus long. **Douze colonnes par temps** était le meilleur compromis. La grille est faite de deux tableaux superposés : le premier marque l'instant où une note commence, le second les cases où elle est tenue.

**Séparation des pièces.** 165 partitions servent à l'apprentissage, 21 à régler les choix, et 39 sont gardées de côté jusqu'à l'évaluation finale. Une pièce n'est jamais dans deux groupes à la fois.

## 3. Le modèle

Le modèle reçoit une fenêtre de quatre mesures dont une partie est effacée, et doit deviner les cases manquantes : c'est un modèle **masqué**, qui voit les deux côtés de la zone à la fois. Un modèle autorégressif, à l'inverse, écrit la musique de gauche à droite, comme un pianiste qui improvise : il ne pourrait pas tenir compte du suffixe.

Le premier réseau était un GRU bidirectionnel, un réseau récurrent qui lit la fenêtre dans les deux sens en gardant en mémoire un résumé de ce qu'il a lu ; tout ce qu'il sait des mesures voisines doit tenir dans ce résumé. Le réseau final est un **transformer** : grâce au mécanisme d'attention, chaque instant de la zone peut regarder directement n'importe quel instant de la fenêtre, par exemple le même temps dans la mesure précédente. Il compte 1,9 million de paramètres et s'entraîne en 1 h 25 sur un Mac.

Pour produire une variante, on remplit la zone colonne par colonne, dans un ordre aléatoire. À chaque colonne, le modèle relit la fenêtre, y compris ce qui vient d'être écrit, et donne pour chaque touche une probabilité de jouer ; on tire au hasard selon ces probabilités. Deux tirages donnent deux versions différentes.

## 4. Améliorer le modèle à l'écoute

Chaque amélioration est partie d'une écoute, suivie d'une mesure pour en trouver la cause.

**Le modèle regardait trop peu autour de la zone.** J'ai mesuré son erreur sur la zone avec les mesures voisines visibles, puis en les effaçant aussi. Les voir ne retirait que 17,5 % de son erreur : il devinait la mesure presque sans regarder autour. Transposer les pièces au hasard pendant l'apprentissage a porté cette part à 21,6 %, puis le passage au transformer **à 29 %**.

**Les notes jouées ensemble frottaient.** Dans les variantes, 15 notes sur 100 frottaient à un demi-ton contre une note qui sonnait déjà, contre 6 chez Bach. J'ai d'abord cru que le modèle ignorait la tonalité, mais ses notes étrangères à la tonalité étaient presque aussi rares que chez Bach. Le problème venait des notes jouées au même instant : le modèle les tirait chacune de son côté, sans qu'aucune sache ce que faisaient les autres. En choisissant les notes d'un accord une par une, et en refusant celle qui frotte contre une note qui sonne déjà, on est passé **à 2 frottements sur 100**.

![Notes d'un accord tirées chacune de leur côté](docs/figures/portee_dissonances.png)
*Figure 1. Fugue BWV 875 de Bach, mesures 2 à 5. En bleu, la mesure réécrite avec des notes tirées chacune de leur côté : 4 notes sur 11 frottent à un demi-ton. Choisies une par une, aucune ne frotte.*

**La limite : les données.** Pour mesurer à quel point le modèle hésite, j'ai regardé quelle chance il donnait aux notes que Bach a réellement écrites dans une mesure cachée : pour la moitié d'entre elles, moins de 7 %. La bonne note fait partie de ses idées, mais noyée parmi beaucoup d'autres. Aucun réglage du tirage ne peut inventer ce qu'il n'a pas appris : **avec 165 partitions, il a vu trop peu de musique.**

## 5. Conditionner le modèle : trois contrôles pour le compositeur

L'objectif n'a jamais été de générer une pièce entière à la place du compositeur. C'est un outil d'aide à la composition, et **tout repose sur le conditionnement** : ce que le compositeur impose, le modèle doit le respecter et s'y adapter. Les trois contrôles s'appliquent au moment où l'on tire les variantes.

**Imposer des notes.** Le compositeur fixe une ou plusieurs notes de la zone (hauteur, instant, durée), et le modèle complète autour. Ces notes sont respectées à 100 %. En revanche, le reste de la mesure s'y adapte peu, même après avoir réentraîné le modèle pour qu'il apprenne à les lire : elles ne retirent que 2 à 6 % de son erreur.

**Choisir le nombre de notes.** Le compositeur demande un nombre de notes pour chaque mesure, par exemple 8 pour une mesure aérée, et le modèle tient la consigne à moins d'une demi-note près. Mais à l'écoute, plus de notes ne donnaient pas une meilleure musique : pour remplir, le modèle empilait des accords là où Bach écrit des lignes. Le problème n'était pas le nombre de notes, mais le rythme.

**Reprendre le rythme d'une mesure.** En comparant chaque mesure à ses voisines, j'ai mesuré qu'**une mesure sur deux reprend exactement le rythme de sa voisine** (52 % pour la précédente, 54 % pour la suivante). Le compositeur désigne donc une mesure, avant ou après la zone, dont on reprend le rythme ; le modèle ne choisit plus que les hauteurs.

![Variante qui reprend le rythme de la dernière mesure](docs/figures/portee_rythme_2.png)
*Figure 2. Le même extrait. En bleu, la mesure réécrite avec le rythme de la dernière mesure de l'extrait : le rythme suit la consigne ; les hauteurs bougent encore peu, avec beaucoup de notes répétées.*

## 6. Évaluation sur des pièces jamais vues

J'ai évalué le modèle sur les 39 pièces mises de côté au début, que ni le modèle ni moi n'avions regardées : 301 fenêtres, 4 variantes chacune, chaque pièce comptée une fois. Deux méthodes naïves servent de comparaison, et réussissent chacune une moitié de l'objectif : recopier la mesure voisine est cohérent mais ne propose rien de nouveau ; tirer des notes au hasard parmi les hauteurs du contexte donne des versions toujours différentes, mais incohérentes.

![Seul le modèle est à la fois varié et cohérent](docs/figures/compromis_test.png)
*Figure 3. Chaque point est une méthode. En abscisse, la différence entre deux variantes d'une même zone (0 : identiques) ; en ordonnée, la ressemblance du rythme avec celui des mesures visibles (0,95 chez le compositeur). L'étiquette donne le nombre de notes sur 100 qui frottent à un demi-ton (6 chez le compositeur).*

Le modèle est le seul à être à la fois varié et cohérent. Laissé libre, son rythme s'éloigne de la pièce ; avec le contrôle du rythme, il rejoint la cohérence de la recopie sans perdre sa variété. **C'est le conditionnement par le compositeur qui rend les variantes cohérentes.** Le modèle fait d'ailleurs presque aussi bien sur ces pièces nouvelles que sur celles qui ont servi à le régler : il n'a pas appris par cœur.

Ces mesures disent que les variantes ressemblent à la pièce, pas qu'elles sont belles. Le modèle frotte trois fois moins que les compositeurs (2 contre 6 sur 100) : ses variantes sont plus sages que l'original. Pour retrouver les notes exactes, la recopie fait mieux (17 % contre 12 %), sauf chez Bach : chez Beethoven ou les romantiques, la musique répète beaucoup, et le modèle ne sait pas encore reconnaître quand une mesure doit en répéter une autre. Seul un test d'écoute dirait si les variantes sont musicalement convaincantes.

## 7. Limites et perspectives

**Les données.** C'est la limite principale. La piste la plus prometteuse serait d'entraîner d'abord le modèle sur un corpus beaucoup plus large, puis de l'affiner sur ces partitions.

**La représentation.** Le modèle ne manipule pas des notes, mais des cases de la grille : pour écrire une noire, il allume une case d'attaque puis onze cases de tenue, sans garantie de les enchaîner correctement. C'est ce qu'on entend dans les notes répétées et isolées. Il pourrait plutôt écrire directement des notes complètes, chacune décrite en une fois par sa hauteur, son début et sa durée, comme on écrit « ré, temps 2, croche » sur une partition. Une noire deviendrait une seule décision au lieu de douze.

**Le tirage et la diffusion.** Aujourd'hui, le modèle remplit la zone en une seule traversée, sans revenir sur ses choix. Les modèles de diffusion d'images (DDPM) procèdent autrement : ils partent d'un bruit et le retirent petit à petit, chaque étape corrigeant la précédente. Pour des notes, l'équivalent du bruit est l'effacement : on remplirait la zone, on en effacerait une partie, on la ferait réécrire, en effaçant de moins en moins, comme le fait Coconet pour les chorals de Bach. Notre modèle sait déjà réécrire des cases effacées : ce tirage en plusieurs tours ne demanderait pas de nouvel entraînement, et relierait ce projet aux modèles de diffusion.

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

Le code réutilisable est dans `src/infilling/`, les réglages dans `configs/`, les résultats chiffrés dans `results/` et les tests dans `tests/`. Les notebooks `notebooks/01` à `09` suivent le projet étape par étape. Pour tirer quatre variantes d'une fenêtre en imposant le rythme de la mesure 4 :

```python
variantes = sample_variants(modele, x, masque, metrique, valide, n_variantes=4, rythme=[4])
```

Les données ASAP et MAESTRO sont sous licence CC BY-NC-SA 4.0. Elles ne sont pas redistribuées ici.

## Références

- F. Foscarin, A. McLeod, P. Rigaux, F. Jacquemard, M. Sakai. *ASAP: a dataset of aligned scores and performances for piano transcription.* ISMIR 2020.
- C. Hawthorne et al. *Enabling factorized piano music modeling and generation with the MAESTRO dataset.* ICLR 2019.
- C.-Z. A. Huang, T. Cooijmans, A. Roberts, A. Courville, D. Eck. *Counterpoint by convolution.* ISMIR 2017.
- G. Hadjeres, L. Crestel. *The Piano Inpainting Application.* arXiv, 2021.
- J. Ho, A. Jain, P. Abbeel. *Denoising diffusion probabilistic models.* NeurIPS 2020.
- S. Rouard, R. San Roman, Y. Adi, A. Roebel. *MusicGen-Stem: multi-stem music generation and edition through autoregressive modeling.* ICASSP 2025.
- E. Picard. *Toward Controllable Music Editing tools: Non Causal Attention and Musical Control in Autoregressive Music Generation Models*, Sorbonne 2026.
