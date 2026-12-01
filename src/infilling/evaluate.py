### Mesures musicales des variantes (étape 5c, réutilisées à l'étape 9)
import numpy as np

import torch
import torch.nn.functional as Fn

from infilling.representation import grid_to_notes
from infilling.sampling import anchor_cells, hidden_measures, rhythm_columns, sample_variants, shared_attacks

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


## Ancrages tirés dans l'original (étape 7) : n vraies notes au hasard par mesure touchée par la zone,
## parmi celles qui commencent dans la zone ; durée = vraie durée. Renvoie [(hauteur MIDI, colonne, durée)].
def anchors_from_original(x, zone, barres, n_par_mesure, rng):
    zone = np.asarray(zone, dtype=bool)
    notes = [(h, a, b - a) for h, a, b in grid_to_notes(np.asarray(x)) if zone[a]]
    bornes = list(barres) + [len(zone)]
    ancrages = []
    for a, b in zip(bornes, bornes[1:]):
        dedans = [n for n in notes if a <= n[1] < b]
        if dedans and n_par_mesure:
            choix = rng.choice(len(dedans), min(n_par_mesure, len(dedans)), replace=False)
            ancrages += [dedans[i] for i in sorted(choix)]
    return ancrages


## Densité voulue (étape 8) : facteur × vraies attaques de chaque mesure cachée, arrondi, au moins ses ancrages
def density_targets(x, mesures, facteur, force_att=None):
    """x : [2, 88, L] ; mesures : sortie de hidden_measures ; renvoie une liste d'entiers."""
    x = torch.as_tensor(np.asarray(x))
    out = []
    for cols in mesures:
        n_anc = int(force_att[:, cols].sum()) if force_att is not None else 0
        out.append(max(int(round(facteur * int(x[0][:, cols].sum()))), n_anc))
    return out


## Source de rythme voisine (étape 8) : pour chaque mesure touchée par la zone, la mesure précédente si elle
## est visible et de même longueur, sinon la suivante, sinon None (rythme libre). Numéros à partir de 1.
def neighbour_sources(metrique, valide, zone):
    zone = np.asarray(zone, dtype=bool)
    n = int(valide.sum())
    bornes = [int(b) for b in np.flatnonzero(np.asarray(metrique[0])) if b < n] + [n]
    M = list(zip(bornes[:-1], bornes[1:]))
    ok = lambda i, L: 0 <= i < len(M) and not zone[M[i][0]:M[i][1]].any() and M[i][1] - M[i][0] == L
    out = []
    for i, (a, e) in enumerate(M):
        if zone[a:e].any():
            out.append(next((j + 1 for j in (i - 1, i + 1) if ok(j, e - a)), None))
    return out


MESURES = ["densité / voulue", "écart par mesure", "communes", "attaques", "rythme", "hors contexte", "frottement", "demi-ton voisin",
           "accords barre", "accords temps", "accords entre", "graves", "accord après accord"]


## Les mesures, sur des fenêtres : l'original, puis les variantes de chaque tirage
def variant_measures(modeles, dataset, ks, n_variantes=4, reglages=None, ancrages_par_mesure=0,
                     facteur_densite=None, rythme_voisin=False):
    """modeles : {nom: réseau} ; reglages : {nom: arguments de sample_variants} (facultatif) ;
    ancrages_par_mesure : vraies notes imposées par mesure touchée par la zone (tirées avec la graine k).
    Renvoie {"original" | nom: {mesure: valeur}} :
    communes = attaques communes avec l'original, ancrages non comptés (Dice) ; respect = part des
    ancrages présents dans les variantes ;
    attaques = nombre moyen d'attaques dans la zone ; rythme, hors contexte, frottement, demi-ton voisin =
    moyennes par grille ; accords barre / temps / entre = part des colonnes jouées qui sont des accords ;
    graves = part des notes d'accord sous le do central ; accord après accord = part des colonnes jouées
    qui suivent un accord et sont elles-mêmes un accord.
    facteur_densite (étape 8) : densité voulue = facteur × vraies attaques de chaque mesure cachée, donnée
    au tirage ; None = le réseau choisit (la densité voulue de référence est alors celle de l'original).
    densité / voulue = attaques obtenues / voulues dans la zone ; écart par mesure = |obtenues − voulues|
    moyen, en notes, par mesure cachée.
    rythme_voisin (étape 8) : chaque mesure cachée reprend le rythme de sa voisine visible (neighbour_sources) ;
    respect rythme = Dice entre les instants joués et ceux de la source, sur les colonnes sous contrôle
    (pour l'original : à quel point Bach reprend déjà le rythme de la voisine)."""
    reglages = reglages or {}
    moy = {c: {m: [] for m in MESURES[:8] + ["respect", "respect rythme"]} for c in ["original", *modeles]}
    cpt = {c: {} for c in ["original", *modeles]}
    for k in ks:
        x, masque, metrique, valide = dataset[k]
        zone = (masque & valide).numpy()
        visible = (~masque & valide).numpy()
        barres = np.flatnonzero(metrique[0].numpy())
        n = int(valide.sum())
        ancrages = anchors_from_original(x, zone, barres, ancrages_par_mesure, np.random.default_rng(int(k)))
        force_att = anchor_cells(ancrages, zone)[0]
        mesures = hidden_measures(metrique, zone)
        voulu = density_targets(x, mesures, facteur_densite or 1.0, force_att)
        densite = voulu if facteur_densite is not None else None
        rythme = neighbour_sources(metrique, valide, zone) if rythme_voisin else None
        if rythme is not None and all(s is None for s in rythme):
            rythme = None
        regle, permis = rhythm_columns(x, metrique, valide, zone, rythme) if rythme else (None, None)
        grilles = {"original": [x]}
        for nom, m in modeles.items():
            grilles[nom] = list(sample_variants(m, x, masque, metrique, valide, n_variantes, graine=int(k),
                                                ancrages=ancrages, densite=densite, rythme=rythme,
                                                **reglages.get(nom, {})))
        for c, gs in grilles.items():
            for g in gs:
                obtenu = [int(torch.as_tensor(np.asarray(g))[0][:, cols].sum()) for cols in mesures]
                if regle is not None:
                    jouees = torch.as_tensor(np.asarray(g))[0].bool().any(dim=0)
                    moy[c]["respect rythme"].append(float(_dice(jouees[regle].numpy(), permis[regle].numpy())))
                moy[c]["densité / voulue"].append(sum(obtenu) / max(sum(voulu), 1))
                moy[c]["écart par mesure"].append(float(np.mean(np.abs(np.subtract(obtenu, voulu)))))
                moy[c]["communes"].append(shared_attacks(torch.as_tensor(np.asarray(g)), x, zone, force_att))
                if ancrages:
                    moy[c]["respect"].append(float(torch.as_tensor(np.asarray(g))[0].bool()[force_att].float().mean()))
                moy[c]["attaques"].append(int(np.asarray(g)[0][:, zone].sum()))
                r = rhythm_similarity(g, x, zone, barres, n)
                h = harmony_stats(g, x, zone, visible)
                if r is not None:
                    moy[c]["rythme"].append(r)
                if h is not None:
                    for m, v in zip(MESURES[5:8], h):
                        moy[c][m].append(v)
                for m, v in chord_counts(g, zone, metrique).items():
                    cpt[c][m] = cpt[c].get(m, 0) + v
    out = {}
    for c in moy:
        d = {m: float(np.mean(v)) if v else float("nan") for m, v in moy[c].items()}
        k_ = cpt[c]
        for p in ("barre", "temps", "entre"):
            d[f"accords {p}"] = k_[f"accords {p}"] / max(k_[f"jouées {p}"], 1)
        d["graves"] = k_["graves"] / max(k_["notes d'accord"], 1)
        d["accord après accord"] = k_["accord après accord"] / max(k_["après accord"], 1)
        out[c] = d
    return out


## Le réseau se sert-il des ancrages ? Perte des attaques sur les cases cachées hors ancrages
## (colonnes sans ancrage), une seule passe, sans puis avec ancrages. Réseau à calque d'ancrages :
## ancrages donnés par le calque ; sinon : colonnes d'ancrage révélées avec l'ancrage seul.
@torch.no_grad()
def anchor_losses(model, dataset, ks, n_par_mesure):
    somme = {"sans": 0.0, "avec": 0.0}
    cases = 0
    for k in ks:
        x, masque, metrique, valide = dataset[k]
        zone = (masque & valide).numpy()
        barres = np.flatnonzero(metrique[0].numpy())
        ancrages = anchors_from_original(x, zone, barres, n_par_mesure, np.random.default_rng(int(k)))
        fa, ft, _ = anchor_cells(ancrages, zone)
        cols = fa.any(dim=0)
        reste = torch.from_numpy(zone) & ~cols                     # colonnes cachées dans les deux cas
        cible = x[0].float()[:, reste]

        def perte(xx, mm, anc=None):
            lg = model(xx[None], mm[None], metrique[None], valide[None],
                       None if anc is None else anc[None])[0, 0][:, reste]
            return float(Fn.binary_cross_entropy_with_logits(lg, cible, reduction="sum"))

        somme["sans"] += perte(x, masque)
        if getattr(model, "ancrages", False):
            somme["avec"] += perte(x, masque, fa)
        else:
            x2 = x.clone()
            x2[:, :, cols] = 0
            x2[0][fa] = 1
            x2[1][ft & cols[None, :]] = 1
            somme["avec"] += perte(x2, masque & ~cols)
        cases += cible.numel()
    return {c: s / cases for c, s in somme.items()}
