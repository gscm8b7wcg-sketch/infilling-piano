# Rapport technique

Ce rapport complète le [README](../README.md) : il détaille les choix, les mesures et les résultats du projet. Toutes les mesures sont faites sur les pièces de validation, sauf la partie 5 (pièces de test). Les chiffres viennent des notebooks `notebooks/05b` à `09` et des fichiers de `results/`.

1. [Données et représentation](#1-données-et-représentation)
2. [Entraînement et performance du modèle](#2-entraînement-et-performance-du-modèle)
3. [Génération de mesures](#3-génération-de-mesures)
4. [Contrôles du compositeur](#4-contrôles-du-compositeur)
5. [Évaluation sur les pièces de test](#5-évaluation-sur-les-pièces-de-test)
6. [Utiliser l'outil sur une partition](#6-utiliser-loutil-sur-une-partition)

## 1. Données et représentation

**Pourquoi ASAP plutôt que MAESTRO.** MAESTRO (environ 1 200 interprétations en MIDI) ne contient ni barres de mesure ni temps : le tempo et la mesure y sont des valeurs par défaut. ASAP aligne 225 partitions (après retrait des doublons « sans reprise ») avec leurs temps et leurs mesures annotés.

**Pourquoi les partitions plutôt que les interprétations.** Placées sur une grille calée sur les vrais temps, 93 % des notes des partitions tombent exactement sur une case, contre une part bien plus faible pour les interprétations, décalées par le jeu du pianiste.

**Résolution de la grille.** Part des notes des partitions qui tombent exactement sur une case, selon le nombre de cases par temps :

| Cases par temps | 4 | 12 | 24 | 48 |
|---|---|---|---|---|
| Notes exactes | 74 % | 92,9 % | 95,7 % | 95,5 % |

12 cases couvrent les doubles croches et les triolets ; 24 n'ajoutent que les triples croches, pour un calcul deux fois plus long. Le reste (environ 4 %) correspond aux nolets, ornements et cadences.

**La grille.** Une partition devient un tableau `[2, 88, T]` : 88 touches, T colonnes de 1/12 de temps, et deux calques (attaques ; notes qui sonnent, attaque comprise). Le calque de tenue distingue deux croches répétées d'une noire tenue.

**Fenêtres et masques.** Le modèle voit des fenêtres de 4 mesures, complétées par du vide jusqu'à 16 temps (192 colonnes). Une ou deux mesures consécutives sont cachées ; une fois sur deux, une partie des colonnes de la zone reste visible (masque partiel), ce qui prépare le remplissage progressif. Fenêtres : 24 801 pour l'apprentissage, 3 364 pour la validation, 6 611 pour le test ; 1,1 % des fenêtres candidates sont écartées (mesures de plus de 16 temps, passages hors mesure).

**Séparation par pièce.** Le partage suit celui de MAESTRO, pièce par pièce : 165 partitions pour l'apprentissage, 21 pour la validation, 39 pour le test. Aucune pièce n'est dans deux groupes, même jouée par un autre interprète.

## 2. Entraînement et performance du modèle

**Entraînement.** Entropie croisée sur les seules cases cachées, moyenne par calque puis somme, sans pondération : les probabilités restent justes, ce qui est indispensable pour tirer au hasard. Les biais de sortie sont initialisés sur la densité moyenne des notes ; sans cela, le réseau restait bloqué sur un plateau « presque jamais de note ». Adam (taux 1e-3), lots de 64, au plus 30 époques, sur la puce M1 d'un Mac (`mps`, PyTorch 2.14.1).

**Les quatre réseaux entraînés** (meilleure époque sur la validation) :

| Réseau | Perte de validation | F1 des attaques | Part de l'erreur retirée par le contexte |
|---|---|---|---|
| Référence « densité seule » | 0,1734 | — | — |
| GRU bidirectionnel | 0,1065 | 0,283 | 17,5 % |
| GRU + transposition aléatoire (± 6 demi-tons) | 0,1010 | 0,310 | 21,6 % |
| Transformer + transposition | 0,1007 | 0,334 | 29,0 % |
| **Transformer + transposition + notes imposées (retenu)** | **0,1005** | **0,334** | — |

La dernière colonne compare l'erreur sur la zone quand les mesures voisines sont visibles et quand elles sont effacées : elle mesure à quel point le réseau se sert du préfixe et du suffixe.

**Sur les pièces de test**, le modèle retenu obtient une perte de 0,1064 (référence 0,1853) et un F1 de 0,355 : il retire 43 % de l'erreur de la référence, autant qu'en validation (42 %). Il n'a pas appris par cœur les pièces qui ont servi à le régler.

**La limite : les données.** Quand une mesure entière est cachée, la moitié des notes réellement écrites par le compositeur reçoivent du modèle moins de 7 % de chances. Le réseau hésite entre beaucoup de possibilités ; avec 165 partitions, il a vu trop peu de musique.

## 3. Génération de mesures

**Tirage.** La zone est remplie colonne par colonne, dans un ordre aléatoire propre à chaque variante. À chaque colonne, le réseau relit toute la fenêtre, y compris les colonnes déjà écrites, et le tirage suit ses probabilités ; la tenue est tirée elle aussi. Écrire tout en une seule passe, ou lire la tenue avec un seuil, donnait des notes quatre fois trop courtes et des zones de plus en plus vides.

**Dissonances.** Tirées indépendamment, les notes d'un même instant ne savent rien les unes des autres : 15 notes sur 100 frottaient à un demi-ton contre une note qui sonnait déjà (6 chez Bach). Les notes étrangères à la tonalité, elles, étaient presque aussi rares que chez Bach (0,101 contre 0,092) : la tonalité n'était pas en cause. Le nombre de notes de chaque colonne est désormais tiré d'abord, puis les hauteurs sont choisies une par une, en refusant toute hauteur à un demi-ton d'une note qui sonne. Résultat : 2 frottements sur 100.

![Notes d'un accord tirées chacune de leur côté](figures/portee_dissonances.png)
*Fugue BWV 875 de Bach, mesures 2 à 5. En bleu, la mesure réécrite avec des notes tirées chacune de leur côté : 4 notes sur 11 frottent à un demi-ton. Choisies une par une, aucune ne frotte.*

**Température.** Rendre le tirage plus prudent ne réduit que les notes hors tonalité (de 0,093 à 0,072), sans effet sur le rythme ni sur les accords : on ne peut pas corriger par le tirage ce que le réseau n'a pas appris.

## 4. Contrôles du compositeur

Les trois contrôles s'appliquent au moment du tirage. Seules les notes imposées ont aussi demandé un réentraînement.

**Notes imposées (ancrages).** Une note fixée (hauteur, instant, durée) est respectée à 100 %. Pour que le réseau s'y adapte, il a été réentraîné avec un calque d'entrée de 88 valeurs par colonne, en lui révélant entre 0 et 25 % des vraies notes de la zone. L'adaptation reste faible : avec 1, 2 ou 4 notes imposées par mesure, l'erreur sur le reste de la zone baisse de 1,6, 2,3 et 3,8 %. Même quand le compositeur écrit lui-même des temps entiers, le temps restant est à peine mieux deviné :

| Zone cachée | Temps déjà écrits | Erreur en moins | Chance médiane des vraies notes |
|---|---|---|---|
| 1 mesure (4 temps) | aucun | — | 9 % |
| | 3 (un seul temps à écrire) | 10 % | 12 % |
| 2 mesures (8 temps) | 3 | 11 % | 10 % |
| | 7 (un seul temps à écrire) | 16 % | 12 % |

**Nombre de notes par mesure.** Un même décalage est ajouté aux logits d'attaque des cases encore cachées de la mesure, pour que la somme des probabilités atteigne le nombre demandé ; l'ordre des préférences du réseau est conservé. La consigne est tenue à 0,3 à 0,5 note près par mesure, contre 5,5 notes d'écart quand le réseau choisit seul. Mais à densité élevée, le réseau empile des accords entre les temps (54 % des instants joués entre les temps sont des accords, contre 35 % chez Bach) au lieu de prolonger des lignes.

**Rythme d'une mesure.** Une mesure reprend exactement le rythme de la précédente dans 52 % des cas, de la suivante dans 54 % ; deux fois sur trois, une mesure visible a le même rythme que la mesure cachée. Le compositeur désigne une mesure : les attaques ne sont permises qu'aux instants où elle joue, avec au moins une note à chacun, et le réseau choisit les hauteurs. Avec la mesure voisine pour source, la part d'accords entre les temps revient au niveau des compositeurs (0,356 contre 0,353).

![Variante qui reprend le rythme de la dernière mesure](figures/portee_rythme.png)
*Même extrait. En bleu, la mesure réécrite avec le rythme de la dernière mesure de l'extrait : le rythme suit la consigne ; les hauteurs bougent peu, avec beaucoup de notes répétées.*

## 5. Évaluation sur les pièces de test

**Protocole.** 39 pièces jamais vues (Beethoven 13, Bach 10, Liszt 5, Schubert 4, Chopin 3, Schumann 2, Debussy 1, Rachmaninov 1) ; 8 fenêtres au plus par pièce (301 au total), 4 variantes par fenêtre ; chaque pièce compte une fois (moyenne par pièce, puis sur les pièces), avec une marge de ± 2 erreurs types. Deux références naïves : recopier la mesure voisine, et tirer des notes au hasard selon la fréquence de chaque hauteur dans le contexte.

![Seul le modèle est à la fois varié et cohérent](figures/compromis_test.png)

| | Variées | Rythme | Frottements sur 100 | Notes de l'original retrouvées |
|---|---|---|---|---|
| Original | | 0,95 | 6 | |
| Recopie de la voisine | 0 | 1,00 | 6 | 17 % |
| Notes au hasard | 0,95 | 0,38 | 15 | 3 % |
| Modèle, libre | 0,88 | 0,84 | 2 | 11 % |
| Modèle, rythme d'une mesure voisine | 0,86 | 1,00 | 2 | 12 % |

« Variées » mesure la différence entre deux variantes d'une même zone (0 : identiques) ; « Rythme », la ressemblance des instants joués avec ceux d'une mesure visible.

**Lecture.** Le modèle est le seul à être à la fois varié et cohérent ; c'est le contrôle du rythme qui lui donne la cohérence rythmique de la recopie. Ses variantes sont plus sages que l'original : la règle contre les demi-tons est plus stricte que les compositeurs. Pour retrouver les notes exactes, la recopie fait mieux, sauf chez Bach :

| Notes retrouvées | Recopie | Modèle, libre | Modèle, rythme |
|---|---|---|---|
| Bach (10 pièces) | 7,5 % | 9,4 % | 9,5 % |
| Beethoven (13 pièces) | 21,3 % | 11,8 % | 12,5 % |
| Autres (16 pièces) | 20,2 % | 11,4 % | 12,1 % |

Les compositeurs classiques et romantiques répètent beaucoup (reprises, marches harmoniques) ; le modèle ne sait pas encore reconnaître quand une mesure doit en répéter une autre. Ces mesures restent statistiques : seul un test d'écoute à l'aveugle dirait si les variantes sont musicalement convaincantes.

## 6. Utiliser l'outil sur une partition

Aujourd'hui, l'outil s'utilise depuis Python, sur les partitions d'ASAP : il a besoin de connaître les temps et les mesures de la pièce, qu'ASAP fournit. Après l'installation et l'entraînement (voir [Reproduire](../README.md#reproduire)), on choisit une fenêtre de quatre mesures dont une partie est cachée, on tire des variantes, puis on écoute le fichier MIDI produit dans MuseScore : il enchaîne l'original et les variantes, séparés par deux mesures vides. Le code se lance depuis la racine du dépôt.

```python
import torch
from infilling.model import build_model
from infilling.sampling import sample_variants, variants_to_midi
from infilling.train import load_config, load_corpus, make_loaders

S = load_config("representation.json")["cases_par_temps"]
F, E = load_config("fenetres.json"), load_config("entrainement.json")
_, val_loader = make_loaders(load_corpus(S, F), S, F, E)       # fenêtres de validation, masques fixes
ds = val_loader.dataset

ck = torch.load("checkpoints/transformer_l192_c4_s0_t6_a.pt", map_location="cpu")
modele = build_model(ck["config_modele"])
modele.load_state_dict(ck["modele"])

k = 31                                                          # fugue BWV 875, mesure 3 cachée
x, masque, metrique, valide = ds[k]
i, debut, fin = ds.index[k]                                     # pièce et colonnes de la fenêtre
variantes = sample_variants(modele, x, masque, metrique, valide, n_variantes=4, rythme=[4])
variants_to_midi(x, variantes, ds.pieces[i], debut, fin, S, "variantes.mid")
```

Les contrôles se passent à `sample_variants` :
- `rythme=[4]` : la zone reprend le rythme de la quatrième mesure de la fenêtre ;
- `densite=[8]` : 8 notes dans la mesure cachée ;
- `ancrages=[(74, 54, 2)]` : un ré 5 imposé à la colonne 54, pendant 2 cases.

La prochaine étape est une commande qui prendrait directement un fichier MIDI exporté d'un logiciel de partition et une plage de mesures, et rendrait les variantes en MIDI et en partition.
