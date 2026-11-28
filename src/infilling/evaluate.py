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


## Accords de la zone (au moins 2 attaques dans une colonne), en comptes à additionner sur les fenêtres :
## colonnes jouées et accords selon la place (début de mesure, début de temps, entre les temps),
## notes d'accord sous le do central, accords juste après une colonne-accord.
def chord_counts(grille, zone, metrique):
    g, met = np.asarray(grille), np.asarray(metrique)
    c = {f"{q} {p}": 0 for p in ("barre", "temps", "entre") for q in ("jouées", "accords")}
    c |= {"notes d'accord": 0, "graves": 0, "après accord": 0, "accord après accord": 0}
    precedent = None
    for col in np.flatnonzero(zone):
        a = np.flatnonzero(g[0][:, col])
        if len(a) == 0:
            continue
        accord = len(a) >= 2
        p = "barre" if met[0, col] else ("temps" if met[1, col] else "entre")
        c[f"jouées {p}"] += 1
        c[f"accords {p}"] += accord
        if accord:
            c["notes d'accord"] += len(a)
            c["graves"] += int((a < 39).sum())               # ligne 39 = do central (MIDI 60)
        if precedent:
            c["après accord"] += 1
            c["accord après accord"] += accord
        precedent = accord
    return c


MESURES = ["attaques", "rythme", "hors contexte", "frottement", "demi-ton voisin",
           "accords barre", "accords temps", "accords entre", "graves", "accord après accord"]


## Les mesures, sur des fenêtres : l'original, puis les variantes de chaque tirage
def variant_measures(modeles, dataset, ks, n_variantes=4, reglages=None):
    """modeles : {nom: réseau} ; reglages : {nom: arguments de sample_variants} (facultatif).
    Renvoie {"original" | nom: {mesure: valeur}} :
    attaques = nombre moyen d'attaques dans la zone ; rythme, hors contexte, frottement, demi-ton voisin =
    moyennes par grille ; accords barre / temps / entre = part des colonnes jouées qui sont des accords ;
    graves = part des notes d'accord sous le do central ; accord après accord = part des colonnes jouées
    qui suivent un accord et sont elles-mêmes un accord."""
    reglages = reglages or {}
    moy = {c: {m: [] for m in MESURES[:5]} for c in ["original", *modeles]}
    cpt = {c: {} for c in ["original", *modeles]}
    for k in ks:
        x, masque, metrique, valide = dataset[k]
        zone = (masque & valide).numpy()
        visible = (~masque & valide).numpy()
        barres = np.flatnonzero(metrique[0].numpy())
        n = int(valide.sum())
        grilles = {"original": [x]}
        for nom, m in modeles.items():
            grilles[nom] = list(sample_variants(m, x, masque, metrique, valide, n_variantes,
                                                graine=int(k), **reglages.get(nom, {})))
        for c, gs in grilles.items():
            for g in gs:
                moy[c]["attaques"].append(int(np.asarray(g)[0][:, zone].sum()))
                r = rhythm_similarity(g, x, zone, barres, n)
                h = harmony_stats(g, x, zone, visible)
                if r is not None:
                    moy[c]["rythme"].append(r)
                if h is not None:
                    for m, v in zip(MESURES[2:5], h):
                        moy[c][m].append(v)
                for m, v in chord_counts(g, zone, metrique).items():
                    cpt[c][m] = cpt[c].get(m, 0) + v
    out = {}
    for c in moy:
        d = {m: float(np.mean(v)) for m, v in moy[c].items()}
        k_ = cpt[c]
        for p in ("barre", "temps", "entre"):
            d[f"accords {p}"] = k_[f"accords {p}"] / max(k_[f"jouées {p}"], 1)
        d["graves"] = k_["graves"] / max(k_["notes d'accord"], 1)
        d["accord après accord"] = k_["accord après accord"] / max(k_["après accord"], 1)
        out[c] = d
    return out
