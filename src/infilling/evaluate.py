### Mesures musicales des variantes (étape 5c, réutilisées à l'étape 9)
import numpy as np

from infilling.sampling import sample_variants

CLASSE = np.arange(88) % 12          # classe de hauteur de chaque ligne (à une constante près)


def _dice(a, b):
    t = a.sum() + b.sum()
    return 2 * (a & b).sum() / t if t else 1.0


## Ressemblance rythmique : pour chaque mesure cachée, Dice entre ses colonnes « au moins une attaque »
## et celles de la mesure visible de même longueur qui lui ressemble le plus ; moyenne sur les mesures cachées.
def rhythm_similarity(grille, x, zone, barres, n_valides):
    """grille, x : [2, 88, L] (variante, original) ; zone : [L] bool ; barres : débuts de mesure.
    Renvoie None si aucune mesure visible n'a la longueur d'une mesure cachée."""
    g, x = np.asarray(grille), np.asarray(x)
    mesures = list(zip(barres, list(barres[1:]) + [n_valides]))
    cachees = [(a, b) for a, b in mesures if zone[a]]
    scores = []
    for a, b in cachees:
        visibles = [(c, d) for c, d in mesures if not zone[c] and d - c == b - a]
        if visibles:
            r = g[0][:, a:b].any(axis=0)
            scores.append(max(_dice(r, x[0][:, c:d].any(axis=0)) for c, d in visibles))
    return float(np.mean(scores)) if scores else None


## Harmonie de la zone, par attaque : (hors contexte, frottement, demi-ton voisin)
## - hors contexte : classe de hauteur presque absente de la tenue visible (< 2 %) ;
## - frottement : à un demi-ton (toutes octaves) d'une note qui sonne dans la même colonne ;
## - demi-ton voisin : deux attaques sur deux touches voisines dans la même colonne.
def harmony_stats(grille, x, zone, visible):
    g, x = np.asarray(grille), np.asarray(x)
    A, T = g[0][:, zone].astype(bool), g[1][:, zone].astype(bool)
    n = A.sum()
    if n == 0:
        return None
    profil = np.bincount(CLASSE, weights=x[1][:, visible].sum(axis=1), minlength=12)
    rare = profil < 0.02 * profil.sum()
    cl = np.zeros((12, A.shape[1]), bool)
    cl_t = np.zeros((12, A.shape[1]), bool)
    np.logical_or.at(cl, CLASSE, A)
    np.logical_or.at(cl_t, CLASSE, T)
    hors = A[rare[CLASSE]].sum() / n
    frottement = (cl & (np.roll(cl_t, 1, 0) | np.roll(cl_t, -1, 0))).sum() / n
    voisin = (A[1:] & A[:-1]).sum() / n
    return hors, frottement, voisin


## Les quatre mesures, moyennes sur des fenêtres : l'original, puis les variantes d'un ou plusieurs modèles
def variant_measures(modeles, dataset, ks, n_variantes=4):
    """modeles : {nom: réseau}. Renvoie {"original" | nom: {mesure: moyenne}}."""
    noms = ["rythme", "hors contexte", "frottement", "demi-ton voisin"]
    res = {c: {m: [] for m in noms} for c in ["original", *modeles]}
    for k in ks:
        x, masque, metrique, valide = dataset[k]
        zone = (masque & valide).numpy()
        visible = (~masque & valide).numpy()
        barres = np.flatnonzero(metrique[0].numpy())
        n = int(valide.sum())
        grilles = {"original": [x]}
        for nom, m in modeles.items():
            grilles[nom] = list(sample_variants(m, x, masque, metrique, valide, n_variantes, graine=int(k)))
        for c, gs in grilles.items():
            for g in gs:
                r = rhythm_similarity(g, x, zone, barres, n)
                h = harmony_stats(g, x, zone, visible)
                if r is not None:
                    res[c]["rythme"].append(r)
                if h is not None:
                    for m, v in zip(noms[1:], h):
                        res[c][m].append(v)
    return {c: {m: float(np.mean(v)) for m, v in d.items()} for c, d in res.items()}
