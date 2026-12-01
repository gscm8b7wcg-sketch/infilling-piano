# Infilling symbolique pour piano

Cet outil permet au compositeur de générer des mesures au sein d'une partition de piano. À partir d'une pièce pour piano (en MIDI) et d'une zone à reconstruire (une ou deux mesures), il propose plusieurs versions de cette zone, en tenant compte à la fois du **préfixe** (ce qui précède la zone) et du **suffixe** (ce qui la suit). Le compositeur écoute, compare et choisit ; l'outil ne compose pas à sa place.

![Fugue de Bach, BWV 875 : la deuxième mesure est cachée](docs/figures/portee_tache.png)
*Figure 1. Les mesures 2 à 5 de la fugue en ré mineur BWV 875 de Bach, qui m'a accompagné pendant tout le projet. La deuxième mesure de l'extrait, en bleu, est cachée ; l'outil doit la réécrire à partir des trois autres. Les figures 2 et 3 reprennent le même extrait.*

## 1. Objectif

Mon objectif était de savoir si un petit modèle, entraîné sur un ordinateur portable avec quelques centaines de partitions, peut proposer des variantes d'une zone qui soient à la fois **diverses**, **cohérentes avec leur contexte**, et **orientables** par le compositeur.

Chacun de ces trois mots se mesure : 
- Variées : les variantes d'une même zone diffèrent entre elles. 
- Cohérentes : leur rythme, leurs accords et leurs dissonances ressemblent à ceux de la pièce
- Orientables : une consigne du compositeur est respectée. 

L'évaluation finale compare le modèle à deux méthodes naïves, sur des pièces qu'il n'a jamais vues.

## 2. Données et représentation

##### Base de données
Le projet a commencé avec [MAESTRO](https://magenta.tensorflow.org/datasets/maestro), environ 1 200 interprétations de piano enregistrées en MIDI. Mais ces fichiers sont des interprétations jouées : ils ne contiennent ni barres de mesure ni temps. Une consigne comme « régénère la mesure 5 » devenait difficile à mettre en place. J'ai donc changé pour [ASAP](https://github.com/fosfrancesco/asap-dataset), qui aligne 225 partitions de piano, de Bach à Rachmaninov, avec leurs temps et leurs mesures annotés.

##### Utilisation des partitions
ASAP propose pour chaque pièce la partition et plusieurs interprétations jouées. Une fois placées sur la grille décrite ci-dessous, les notes des partitions tombent juste dans 93 % des cas. Celles des interprétations s'en écartent souvent, à cause du jeu du pianiste (rubato, décalages). L'objectif étant de développer **un outil de composition**, j'ai décidé de garder les partitions.

##### Découpage des mesures
Chaque partition devient une grille où chaque ligne représente une des 88 touches du piano, et chaque colonne la plus petite durée retenue. Avec seulement 4 colonnes par temps, les triolets et les mesures ternaires tombaient mal : seules 74 % des notes étaient exactes. Avec **12 colonnes**, on a à la fois les doubles croches (12 = 4 × 3) et les triolets (12 = 3 × 4) : 93 % des notes tombent juste. Passer à 24 n'ajoutait que les triples croches (96 %), pour un calcul deux fois plus long. Douze était le meilleur compromis.

En réalité, la grille est faite de deux tableaux superposés de même taille. Le premier marque  l'instant où une note commence, son attaque, et le second marque les cases où la note est tenue.

##### Séparation des pièces
165 partitions servent à l'apprentissage, 21 à régler les choix, 39 sont gardées de côté jusqu'à l'évaluation finale. Une pièce n'est jamais dans deux groupes à la fois.

## 3. Le modèle

Le modèle reçoit une fenêtre de quatre mesures dont une partie est effacée, et doit deviner les cases manquantes : c'est un modèle **masqué**. Il voit les deux côtés de la zone à la fois. Un modèle **autorégressif**, à l'inverse, écrit la musique de gauche à droite, note après note, comme un pianiste qui improvise : il ne pourrait pas tenir compte du suffixe.

Le premier réseau était un **GRU bidirectionnel**, un réseau récurrent. Il lit la fenêtre colonne par colonne, une fois de gauche à droite et une fois de droite à gauche, en gardant en mémoire un résumé de ce qu'il a lu. Sa limite : tout ce qu'il sait des mesures voisines doit tenir dans ce résumé.

Le réseau final est un **transformer**. Grâce au mécanisme d'attention, chaque instant de la zone peut aller regarder directement n'importe quel instant de la fenêtre, par exemple le même temps dans la mesure précédente. Il compte 1,9 million de paramètres et s'entraîne en 1 h 25 sur un Mac.

Pour produire une variante, on remplit la zone colonne par colonne, dans un ordre aléatoire. À chaque colonne, le modèle relit la fenêtre, y compris ce qui vient d'être écrit, et donne pour chaque touche une probabilité de jouer. On tire au hasard selon ces probabilités : deux tirages donnent deux versions différentes.

## 4. Amélioration du modèle

Chaque amélioration est partie d'une écoute et d'un constat des variations produites par le modèle.

**Le modèle regardait trop peu autour de la zone.** Pour savoir si le modèle utilisait vraiment le préfixe et le suffixe, j'ai mesuré son erreur sur la zone dans deux situations : avec les mesures voisines visibles, puis en effaçant aussi les mesures voisines. Si le modèle s'appuyait beaucoup sur elles, son erreur aurait dû être bien plus basse quand il les voit. Ce n'était pas le cas : sur 100 points d'erreur, voir les voisines n'en retirait que **17,5**. Il devinait la mesure presque sans regarder autour. Deux changements ont augmenté cette part :
- transposer les pièces au hasard pendant l'apprentissage, pour lui montrer plus d'exemples : les voisines retirent alors **21,6 %** d'erreur ;
- remplacer le GRU par un transformer, qui peut regarder directement n'importe quel instant de la fenêtre : **29 %** en moins .

**Les notes jouées ensemble étaient dissonantes.** Dans les variantes, 15 notes sur 100 frottaient à un demi-ton contre une note qui sonnait déjà. Chez Bach, c'est 6 sur 100. J'ai d'abord cru que le modèle ignorait la tonalité, mais ses notes étrangères à la tonalité étaient presque aussi rares que chez Bach. Le problème venait des notes jouées au même instant : le modèle tirait chacune de son côté, sans qu'aucune sache ce que faisaient les autres. En choisissant les notes d'un accord une par une, et en refusant celle qui frotte contre une note qui sonne déjà, on est passé à **2 frottements sur 100**.

![Notes tirées chacune de leur côté](docs/figures/portee_dissonances_separees.png)
![Notes d'un accord choisies une par une](docs/figures/portee_dissonances_une_par_une.png)
*Figure 2. Le même extrait ; en bleu, la mesure écrite par le modèle. En haut, les notes sont tirées chacune de leur côté : 4 notes sur 11 frottent à un demi-ton. En bas, les notes d'un accord sont choisies une par une : aucun frottement, comme dans l'original.*

**La limite : les données.** Pour mesurer à quel point le modèle hésite, j'ai regardé quelle chance il donnait aux notes que Bach a réellement écrites dans une mesure cachée. Pour la moitié d'entre elles, il leur donnait **moins de 7% de chances**. La bonne note fait partie de ses idées, mais noyée parmi beaucoup d'autres. Aucun réglage du tirage ne peut inventer ce qu'il n'a pas appris : avec 165 partitions, il a vu trop peu de musique.

## 5. Conditionner le modèle : trois contrôles pour le compositeur

L'objectif n'a jamais été de construire un outil qui génère une pièce entière à la place du compositeur. C'est un outil d'aide à la composition, et tout repose sur le conditionnement : ce que le compositeur impose, le modèle doit le respecter et s'y adapter. J'ai mis en place trois contrôles, appliqués au moment où l'on tire les variantes.

#### 5.1 Imposer des notes

Le compositeur fixe une ou plusieurs notes de la zone (hauteur, instant, durée), et le modèle complète autour. Ces notes sont respectées à 100 %. En revanche, le reste de la mesure s'y adapte peu, même après avoir réentraîné le modèle pour qu'il apprenne à lire ces notes imposées : elles ne retirent que 2 à 6 % d'erreur.

#### 5.2 Choisir le nombre de notes

Le compositeur demande un nombre de notes pour chaque mesure, par exemple 8 pour une mesure aérée. Le modèle tient la consigne à moins d'une demi-note près. Mais à l'écoute, plus de notes ne donnaient pas une meilleure musique : pour remplir, le modèle empilait des accords là où Bach écrit des lignes. Le problème n'était pas le nombre de notes, mais le rythme.

#### 5.3 Reprendre le rythme d'une mesure

Une des difficultés relevées était la cohérence rythmique des mesures générées. En comparant chaque mesure à ses voisines, j'ai mesuré qu'une mesure sur deux reprend **exactement** le rythme de la mesure précédente (52 % des cas), et autant celui de la suivante (54 %). Deux fois sur trois, au moins une mesure visible de la fenêtre a exactement le même rythme que la mesure cachée.

Permettre au compositeur de désigner une mesure, avant ou après la zone, dont on reprend le rythme laisse au modèle le seul choix des hauteurs, et contourne ainsi ce problème. 

![Variante libre](docs/figures/portee_rythme_libre.png)
![Variante qui reprend le rythme de la dernière mesure (1)](docs/figures/portee_rythme_1.png)
![Variante qui reprend le rythme de la dernière mesure (2)](docs/figures/portee_rythme_2.png)
*Figure 3. Le même extrait ; en bleu, la mesure écrite par le modèle. D'abord une variante libre, puis deux variantes qui reprennent le rythme de la dernière mesure de l'extrait (mesure 5 de la fugue). Le rythme suit la consigne ; les hauteurs bougent encore peu, avec beaucoup de notes répétées.*

## 6. Évaluation sur des pièces jamais vues

L'évaluation reprend la question de départ : sur des pièces qu'il n'a jamais vues, le modèle propose-t-il des variantes à la fois **variées** et **cohérentes** ? J'ai utilisé les 39 pièces mises de côté au début, que ni le modèle ni moi n'avions regardées : 301 fenêtres, 4 variantes chacune. Chaque pièce compte une fois, quelle que soit sa longueur.

Pour juger, il faut des points de comparaison. J'ai choisi deux méthodes naïves qui réussissent chacune une moitié de l'objectif. **Recopier la mesure voisine** est forcément cohérent, mais ne propose jamais rien de nouveau. **Tirer des notes au hasard** parmi les hauteurs du contexte donne des versions toujours différentes, mais sans aucune cohérence. Un bon outil doit faire mieux que les deux à la fois.

Trois mesures traduisent l'objectif :
- **variées** : à quel point deux variantes d'une même zone diffèrent (0 : identiques ; 1 : aucune note en commun) ;
- **cohérentes, côté rythme** : à quel point le rythme de la zone ressemble à celui des mesures visibles (1 : même rythme que l'une d'elles ; chez le compositeur, 0,95) ;
- **cohérentes, côté harmonie** : combien de notes sur 100 frottent à un demi-ton contre une note qui sonne (chez le compositeur, 6).

![Seul le modèle est à la fois varié et cohérent](docs/figures/compromis_test.png)
*Figure 4. Chaque point est une méthode. À droite, des variantes plus différentes les unes des autres ; en haut, un rythme plus proche de celui de la pièce.*

| | Variées | Rythme | Frottements sur 100 | Notes de l'original retrouvées |
|---|---|---|---|---|
| Original | | 0,95 | 6 | |
| Recopie de la voisine | 0 | 1,00 | 6 | 17 % |
| Notes au hasard | 0,95 | 0,38 | 15 | 3 % |
| Modèle, libre | 0,88 | 0,84 | 2 | 11 % |
| Modèle, rythme d'une mesure voisine | 0,86 | 1,00 | 2 | 12 % |

**Ce que montre l'évaluation.** Les deux méthodes naïves occupent chacune un coin de la figure : la recopie en haut à gauche (cohérente, jamais variée), le hasard en bas à droite (varié, incohérent). Le modèle est le seul à se placer en haut à droite. Laissé libre, il est déjà varié et harmonieux, mais son rythme s'éloigne de la pièce (0,84). Avec le contrôle du rythme (partie 5.3), il atteint la cohérence rythmique de la recopie sans perdre sa variété. C'est le résultat central du projet : **c'est le conditionnement par le compositeur qui rend les variantes cohérentes**, et non le modèle seul. Sur ces pièces nouvelles, le modèle fait d'ailleurs presque aussi bien que sur celles qui ont servi à le régler : il n'a pas appris par cœur.

**Ce qu'elle ne montre pas.** Ces mesures vérifient que les variantes ressemblent statistiquement à la pièce, pas qu'elles sont belles. Deux résultats invitent aussi à la prudence. D'abord, le modèle frotte trois fois moins que les compositeurs (2 contre 6 sur 100) : la règle qui interdit les demi-tons est plus stricte que Bach, et rend les variantes plus sages que l'original. Ensuite, pour retrouver les notes exactes de l'original, la recopie fait mieux que le modèle (17 % contre 12 %), sauf chez Bach. Chez Beethoven ou les romantiques, la musique répète beaucoup : reprises, marches harmoniques, motifs qui reviennent. Le modèle ne sait pas encore reconnaître quand une mesure doit simplement en répéter une autre. Seul un test d'écoute dirait si les variantes sont musicalement convaincantes.

## 7. Limites et perspectives

**Les données :** C'est la limite principale. La piste la plus prometteuse serait d'entraîner d'abord le modèle sur un corpus beaucoup plus large, puis de l'affiner sur ces partitions.

**La représentation :** Aujourd'hui, le modèle ne manipule pas des notes, mais des cases de la grille. Pour écrire une noire, il doit allumer une case d'attaque puis onze cases de tenue, en prenant une décision à chaque case, et rien ne garantit qu'il les enchaîne correctement. C'est ce qu'on entend dans les notes répétées et isolées. Une autre façon de présenter la musique au modèle serait de lui faire écrire directement des notes complètes. Chaque note serait décrite en une seule fois par trois informations, sa hauteur, son début et sa durée, comme on écrit « ré, temps 2, croche » sur une partition. Une noire deviendrait une seule décision au lieu de douze, et le modèle raisonnerait en notes et en lignes, comme un compositeur. C'est le choix de nombreux modèles récents de musique symbolique.

**Le tirage, et la diffusion :** Aujourd'hui, le modèle remplit la zone en une seule traversée, sans jamais revenir sur ses choix. Les modèles de diffusion d'images (DDPM) procèdent autrement : ils partent d'un bruit et le retirent petit à petit, en plusieurs étapes, chaque étape corrigeant la précédente. Pour des notes, l'équivalent du bruit est l'effacement. On remplirait la zone, on en effacerait une partie au hasard, on la ferait réécrire, et on recommencerait en effaçant de moins en moins, comme le fait Coconet pour les chorals de Bach. Notre modèle sait déjà réécrire des cases effacées : ce tirage en plusieurs tours ne demanderait pas de nouvel entraînement. Cette piste relie ce projet aux modèles de diffusion.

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

Le code réutilisable est dans `src/infilling/`, les réglages dans `configs/`, et les résultats chiffrés dans `results/`. Les tests sont dans `tests/`. Les notebooks `notebooks/01` à `09` suivent le projet étape par étape. Pour tirer quatre variantes d'une fenêtre en imposant le rythme de la mesure 4 :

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
