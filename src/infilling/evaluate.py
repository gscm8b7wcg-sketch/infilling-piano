### Mesures musicales des variantes (étape 5c, réutilisées à l'étape 9)
import numpy as np

import torch
import torch.nn.functional as Fn

from infilling.representation import grid_to_notes
from infilling.sampling import (anchor_cells, clean_holds, hidden_measures, rhythm_columns, sample_variants,
                                shared_attacks)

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


## Étape 9 : deux références et la diversité
def _mesures_fenetre(metrique, valide, zone):
    n = int(valide.sum())
    bornes = [int(b) for b in np.flatnonzero(np.asarray(metrique[0])) if b < n] + [n]
    return [(a, e) for a, e in zip(bornes[:-1], bornes[1:]) if zone[a:e].any()]


## Référence 1, la recopie : chaque mesure touchée par la zone reprend les colonnes correspondantes de sa voisine
## visible de même longueur (neighbour_sources) ; sans voisine, silence. Une seule « variante » (déterministe).
def neighbour_copy(x, masque, metrique, valide):
    zone = (masque & valide).numpy()
    n = int(valide.sum())
    bornes = [int(b) for b in np.flatnonzero(np.asarray(metrique[0])) if b < n] + [n]
    M = list(zip(bornes[:-1], bornes[1:]))
    g = x.clone()
    g[..., torch.from_numpy(zone)] = 0
    for (a, e), s in zip(_mesures_fenetre(metrique, valide, zone), neighbour_sources(metrique, valide, zone)):
        if s is None:
            continue
        c = M[s - 1][0]
        cols = a + np.flatnonzero(zone[a:e])
        g[:, :, cols] = x[:, :, cols - a + c]
    return clean_holds(g[None], zone)


## Référence 2, le hasard : à chaque colonne cachée, chaque hauteur attaque avec sa fréquence d'attaque dans la
## partie visible de la fenêtre ; chaque note dure la durée médiane des notes visibles (coupée à la fin de la zone).
def random_notes(x, masque, valide, n_variantes, rng):
    zone = (masque & valide).numpy()
    visible = (~masque & valide).numpy()
    xa = np.asarray(x)
    freq = xa[0][:, visible].mean(axis=1) if visible.any() else np.zeros(88)
    durees = [b - a for _, a, b in grid_to_notes(xa) if visible[a]]
    d = int(np.median(durees)) if durees else 1
    cols = np.flatnonzero(zone)
    out = x[None].repeat(n_variantes, 1, 1, 1).clone()
    out[..., torch.from_numpy(zone)] = 0
    for v in range(n_variantes):
        att = rng.random((88, len(cols))) < freq[:, None]
        for h, j in zip(*np.nonzero(att)):
            c = cols[j]
            out[v, 0, h, c] = 1
            fin = c + 1
            while fin < min(c + d, len(zone)) and zone[fin]:
                fin += 1
            out[v, 1, h, c:fin] = 1
    return clean_holds(out, zone)


## Diversité : 1 − Dice moyen des attaques de la zone entre deux variantes de la même fenêtre (0 = toutes pareilles)
def diversity(variantes, zone):
    A = [np.asarray(v)[0][:, zone].astype(bool) for v in variantes]
    paires = [(i, j) for i in range(len(A)) for j in range(i + 1, len(A))]
    if not paires:
        return float("nan")
    return float(np.mean([1 - _dice(A[i], A[j]) for i, j in paires]))


MESURES = ["densité / voulue", "écart par mesure", "communes", "attaques", "rythme", "hors contexte", "frottement", "demi-ton voisin",
           "accords barre", "accords temps", "accords entre", "graves", "accord après accord"]


## Les mesures, sur des fenêtres : l'original, puis les variantes de chaque tirage
def variant_measures(modeles, dataset, ks, n_variantes=4, reglages=None, ancrages_par_mesure=0,
                     facteur_densite=None, rythme_voisin=False):
    """modeles : {nom: réseau, ou fonction (x, masque, metrique, valide, k) -> [N, 2, 88, L]} ; reglages : {nom: arguments de sample_variants} (facultatif) ;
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
    moy = {c: {m: [] for m in MESURES[:8] + ["respect", "respect rythme", "diversité"]} for c in ["original", *modeles]}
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
            if not isinstance(m, torch.nn.Module):                       # référence ou réglage tout fait
                grilles[nom] = list(m(x, masque, metrique, valide, k))
                continue
            grilles[nom] = list(sample_variants(m, x, masque, metrique, valide, n_variantes, graine=int(k),
                                                ancrages=ancrages, densite=densite, rythme=rythme,
                                                **reglages.get(nom, {})))
        for c, gs in grilles.items():
            if len(gs) > 1:
                moy[c]["diversité"].append(diversity(gs, zone))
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


## Temps fournis par le compositeur (étape 7, question de l'apprenant) : dans une zone d'une ou deux mesures
## de temps entiers, un temps cible est tiré ; on révèle r autres temps entiers (vraies colonnes) et on mesure,
## sur le temps cible, la perte des attaques et la probabilité donnée aux vraies attaques.
@torch.no_grad()
def revealed_beats(model, dataset, ks, cases_par_temps, reveles=(0, 1, 3, "tous sauf un")):
    """Renvoie {(mesures cachées, r): {"perte", "mediane", "sures", "notes"}} ; r = temps révélés.
    "mediane" : probabilité médiane des vraies attaques du temps cible ; "sures" : part au-dessus de 0,5."""
    S = cases_par_temps
    acc = {}
    for k in ks:
        x, masque, metrique, valide = dataset[k]
        z = np.flatnonzero((masque & valide).numpy())
        if len(z) not in (4 * S, 8 * S) or int(np.asarray(metrique[1])[z].sum()) != len(z) // S:
            continue                                                    # zone de 1 ou 2 mesures de 4 temps
        temps = [z[i * S:(i + 1) * S] for i in range(len(z) // S)]
        rng = np.random.default_rng(int(k))
        cible = int(rng.integers(len(temps)))
        autres = rng.permutation([t for t in range(len(temps)) if t != cible])
        for r in sorted({len(temps) - 1 if r == "tous sauf un" else r for r in reveles}):
            mm = masque.clone()
            for t in autres[:r]:
                mm[temps[t]] = False
            lg = model(x[None], mm[None], metrique[None], valide[None])[0, 0][:, temps[cible]]
            vrai = x[0][:, temps[cible]].float()
            d = acc.setdefault((len(temps) // 4, r), {"perte": 0.0, "cases": 0, "p": []})
            d["perte"] += float(Fn.binary_cross_entropy_with_logits(lg, vrai, reduction="sum"))
            d["cases"] += vrai.numel()
            d["p"] += torch.sigmoid(lg)[vrai.bool()].tolist()
    return {c: {"perte": d["perte"] / d["cases"], "mediane": float(np.median(d["p"])),
                "sures": float(np.mean(np.array(d["p"]) > 0.5)), "notes": len(d["p"])} for c, d in sorted(acc.items())}


## Étape 9 : évaluation sur le test
TEST_MESURES = ["communes", "diversité", "rythme", "hors contexte", "frottement", "accords entre", "densité / voulue"]


def test_dataset(pieces, S, F, E):
    """Fenêtres des pièces de test, masques tirés une fois pour toutes (graine d'entraînement + 2)."""
    from infilling.train import WindowDataset
    return WindowDataset([p for p in pieces if p["split"] == "test"], S, F, E["graine"] + 2, masques_fixes=True)


def test_windows(dataset, par_piece, graine=0):
    """{numéro de pièce: [fenêtres]} : par pièce, par_piece fenêtres tirées parmi context_windows (graine fixe)."""
    from infilling.train import context_windows
    rng = np.random.default_rng(graine)
    groupes = {}
    for k in context_windows(dataset):
        groupes.setdefault(dataset.index[k][0], []).append(k)
    return {i: sorted(rng.choice(ks, min(par_piece, len(ks)), replace=False).tolist())
            for i, ks in sorted(groupes.items())}


def test_methods(model, n_variantes=4):
    """Les quatre méthodes de l'étape 9 : {nom: fonction (x, masque, metrique, valide, k) -> [N, 2, 88, L]}."""
    def rythme_voisin(x, masque, metrique, valide, k):
        r = neighbour_sources(metrique, valide, (masque & valide).numpy())
        return sample_variants(model, x, masque, metrique, valide, n_variantes, graine=int(k),
                               rythme=None if all(s is None for s in r) else r)
    return {
        "recopie de la voisine": lambda x, masque, metrique, valide, k: neighbour_copy(x, masque, metrique, valide),
        "notes au hasard": lambda x, masque, metrique, valide, k:
            random_notes(x, masque, valide, n_variantes, np.random.default_rng(int(k))),
        "modèle, libre": lambda x, masque, metrique, valide, k:
            sample_variants(model, x, masque, metrique, valide, n_variantes, graine=int(k)),
        "modèle + rythme de la voisine": rythme_voisin,
    }


def summarize(par_piece, cles):
    """par_piece : liste de {méthode: {mesure: valeur}} (une par pièce) -> {méthode: {mesure: (moyenne, marge)}},
    marge = 2 erreurs types sur les pièces (valeurs manquantes ignorées)."""
    out = {}
    for c in cles:
        out[c] = {}
        for m in TEST_MESURES:
            v = np.array([d[c][m] for d in par_piece], dtype=float)
            v = v[~np.isnan(v)]
            moyenne = float(v.mean()) if len(v) else float("nan")
            marge = float(2 * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan")
            out[c][m] = (moyenne, marge)
    return out


def test_evaluation(model, dataset, fenetres, n_variantes=4, progression=None):
    """fenetres : sortie de test_windows. Renvoie (par pièce, toutes pièces, par compositeur).
    Chaque pièce compte une fois : mesures moyennées sur ses fenêtres, puis sur les pièces."""
    methodes = test_methods(model, n_variantes)
    par_piece = {}
    for n, (i, ks) in enumerate(fenetres.items()):
        compositeur, titre = dataset.pieces[i]["row"]["composer"], dataset.pieces[i]["row"]["title"]
        r = variant_measures(methodes, dataset, ks, n_variantes)
        par_piece[f"{compositeur} / {titre}"] = {c: {m: r[c][m] for m in TEST_MESURES} for c in r}
        if progression:
            progression(n + 1, len(fenetres), compositeur, titre)
    cles = ["original", *methodes]
    toutes = summarize(list(par_piece.values()), cles)
    groupes = {}
    for nom, d in par_piece.items():
        c = nom.split(" / ")[0]
        groupes.setdefault(c if c in ("Bach", "Beethoven") else "autres", []).append(d)
    par_compositeur = {g: summarize(ds, cles) | {"n_pieces": len(ds)} for g, ds in groupes.items()}
    return par_piece, toutes, par_compositeur
