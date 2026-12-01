### Tirage de variantes de la zone cachée (étape 6)
import numpy as np
import torch

from infilling.asap import read_annotations, score_paths
from infilling.representation import PITCH_MAX, PITCH_MIN, first_downbeat, grid_to_midi, grid_to_notes


## Nombre de colonnes révélées à chaque passe : parts aussi égales que possible
def reveal_schedule(n_caches, n_passes):
    n_passes = max(1, min(n_passes, n_caches))
    return [len(p) for p in np.array_split(np.arange(n_caches), n_passes)]


## Tenue cohérente dans la zone : attaque => tenue, et une tenue sans attaque ne compte
## que si la note sonnait déjà dans la colonne précédente (sinon elle est retirée).
def clean_holds(grille, zone):
    """grille : [N, 2, 88, L] uint8 (modifiée en place) ; zone : [L] bool."""
    zone = np.asarray(zone, dtype=bool)
    att, ten = grille[:, 0], grille[:, 1]
    for c in np.flatnonzero(zone):
        avant = ten[..., c - 1] if c > 0 else torch.zeros_like(ten[..., c])
        ten[..., c] = att[..., c] | (ten[..., c] & avant)
    return grille


## Classe de hauteur (do, do#, ...) de chaque ligne de la grille, à une constante près
CLASSE = torch.arange(88) % 12


def _voisines(present):
    """present : [12] bool -> classes à un demi-ton d'une classe présente."""
    return present.roll(1) | present.roll(-1)


## Une colonne, notes choisies une par une (étape 6b) : n hauteurs tirées au hasard selon leur
## probabilité, sans remise ; une hauteur à un demi-ton (toutes octaves) d'une note qui sonne
## déjà ou d'une note déjà choisie est refusée. S'il ne reste rien de permis : moins de notes.
def choose_column(p, n, sonne, generator=None):
    """p : [88] probabilités d'attaque ; n : nombre de notes ; sonne : [88] bool (notes tenues).
    Renvoie [88] bool : les attaques choisies."""
    choisi = torch.zeros(88, dtype=torch.bool)
    present = torch.zeros(12, dtype=torch.bool)
    present[CLASSE[sonne]] = True
    interdit = _voisines(present)
    for _ in range(n):
        w = p * ~interdit[CLASSE] * ~choisi
        if w.sum() <= 0:
            break
        q = int(torch.multinomial(w, 1, generator=generator))
        choisi[q] = True
        present[CLASSE[q]] = True
        interdit = _voisines(present)
    return choisi


## Mesures touchées par la zone (étape 8) : pour chacune, ses colonnes cachées ([L] bool)
def hidden_measures(metrique, zone):
    """metrique : [2, L] ; zone : [L] bool. Renvoie une liste de [L] bool, dans l'ordre des mesures."""
    zone = torch.as_tensor(np.asarray(zone, dtype=bool))
    bornes = list(np.flatnonzero(np.asarray(metrique[0]))) + [len(zone)]
    out = []
    for a, b in zip(bornes, bornes[1:]):
        cols = torch.zeros(len(zone), dtype=torch.bool)
        cols[a:b] = zone[a:b]
        if cols.any():
            out.append(cols)
    return out


## Cran commun ajouté aux logits pour que la somme des probabilités tombe sur le budget (étape 8)
def density_shift(logits, budget, iterations=40):
    """logits : tenseur quelconque ; budget >= 0. Renvoie s tel que sigmoid(logits + s).sum() ≈ budget.
    Même cran pour toutes les cases : l'ordre des préférences du réseau est gardé."""
    if logits.numel() == 0:
        return 0.0
    budget = min(float(budget), logits.numel() - 1e-3)
    bas, haut = -30.0, 30.0
    for _ in range(iterations):                        # dichotomie : la somme croît avec s
        s = (bas + haut) / 2
        if torch.sigmoid(logits + s).sum() < budget:
            bas = s
        else:
            haut = s
    return (bas + haut) / 2


## Rythme d'une mesure (étape 8) : les instants joués d'une mesure visible, recopiés dans une mesure cachée
def rhythm_columns(x, metrique, valide, zone, sources):
    """sources : pour chaque mesure touchée par la zone (ordre de hidden_measures), le numéro (à partir de 1)
    d'une mesure visible de la fenêtre, de même longueur, dont on reprend le rythme ; None = rythme libre.
    Renvoie deux [L] bool : regle (colonnes cachées sous contrôle), permis (celles où la source joue)."""
    zone = np.asarray(zone, dtype=bool)
    n = int(valide.sum())
    bornes = [int(b) for b in np.flatnonzero(np.asarray(metrique[0])) if b < n] + [n]
    M = list(zip(bornes[:-1], bornes[1:]))
    cachees = [i for i, (a, e) in enumerate(M) if zone[a:e].any()]
    assert len(sources) == len(cachees), \
        f"rythme : {len(cachees)} source(s) attendue(s), une par mesure touchée par la zone"
    regle = torch.zeros(len(zone), dtype=torch.bool)
    permis = torch.zeros(len(zone), dtype=torch.bool)
    for i, s in zip(cachees, sources):
        if s is None:
            continue
        assert 1 <= s <= len(M), f"rythme : la fenêtre n'a pas de mesure {s}"
        (a, e), (c, d) = M[i], M[s - 1]
        assert not zone[c:d].any() and d - c == e - a, \
            f"rythme : la mesure {s} doit être visible et de même longueur que la mesure {i + 1}"
        dedans = torch.from_numpy(zone[a:e].copy())
        jouees = torch.as_tensor(np.asarray(x[0][:, c:d])).bool().any(dim=0)
        regle[a:e] |= dedans
        permis[a:e] |= dedans & jouees
    return regle, permis


@torch.no_grad()
def sample_variants(model, x, masque, metrique, valide, n_variantes=4, n_passes=None,
                    temperature=1.0, tenue="tirage", seuil_tenue=0.5, colonne="une_par_une",
                    ancrages=None, densite=None, rythme=None, graine=0):
    """N variantes de la zone cachée d'une fenêtre.

    x [2, 88, L] uint8, masque [L] bool, metrique [2, L], valide [L] bool (une fenêtre, sur le CPU).
    À chaque passe : le réseau lit la fenêtre (colonnes déjà écrites comprises), puis une partie
    des colonnes encore cachées est écrite, dans un ordre aléatoire propre à chaque variante.
    n_passes = None : une colonne par passe (réglage retenu) ; n_passes = 1 : tout en une fois.
    Attaques tirées au hasard (probabilité = sigmoid(logits / température)).
    Tenue : tenue = "tirage" -> tirée au hasard avec sa probabilité (réglage retenu) ;
    tenue = "seuil" -> probabilité de tenue > seuil_tenue.
    Colonne : colonne = "une_par_une" (réglage retenu, étape 6b) -> nombre de notes tiré à pile ou face,
    puis hauteurs choisies une par une, sans demi-ton contre ce qui sonne (choose_column) ;
    colonne = "independante" -> chaque hauteur tirée à pile ou face (étape 6).
    Ancrages (étape 7) : liste de (hauteur MIDI, colonne d'attaque, durée en cases), attaque dans la zone.
    Leurs colonnes d'attaque sont écrites en premier ; la note est imposée, tenue sur sa durée
    (coupée à la fin de la zone), sans autre attaque de la même hauteur pendant ce temps ;
    les autres notes de ces colonnes évitent le demi-ton contre elle (mode une_par_une).
    Densité (étape 8) : liste d'un nombre d'attaques voulu par mesure touchée par la zone (dans l'ordre,
    voir hidden_measures), ancrages compris ; None = le réseau choisit. À chaque passe et pour chaque
    mesure : budget = voulu − attaques déjà écrites − ancrages encore à écrire ; un même cran est ajouté
    aux logits d'attaque des cases encore cachées de la mesure pour que leurs probabilités somment au budget.
    Rythme (étape 8) : liste d'une source par mesure touchée par la zone (voir rhythm_columns), mode une_par_une ;
    dans une mesure sous contrôle, attaques seulement aux instants où la source joue, et au moins une note
    à chacun (les ancrages restent imposés) ; les hauteurs restent celles du réseau.
    Renvoie [N, 2, 88, L] uint8 : les cases visibles sont celles de x, la zone est remplie.
    """
    assert tenue in ("tirage", "seuil")
    assert colonne in ("independante", "une_par_une")
    model.eval()
    device = next(model.parameters()).device
    g = torch.Generator().manual_seed(graine)
    zone = (masque & valide).numpy()
    colonnes = np.flatnonzero(zone)
    N = n_variantes

    grille = x[None].repeat(N, 1, 1, 1).clone()
    grille[..., torch.from_numpy(zone)] = 0
    cache = torch.from_numpy(zone)[None].repeat(N, 1)                      # [N, L] encore à écrire
    ordres = [colonnes[torch.randperm(len(colonnes), generator=g).numpy()] for _ in range(N)]
    force_att, force_ten, bloque = anchor_cells(ancrages or [], zone)    # [88, L] bool chacun
    if ancrages:                                                         # colonnes d'ancrage d'abord
        premier = force_att.any(dim=0).numpy()
        ordres = [np.concatenate([o[premier[o]], o[~premier[o]]]) for o in ordres]
    # réseau qui lit un calque d'ancrages (étape 7, version apprise) : on le lui donne
    calque = force_att[None].repeat(N, 1, 1) if getattr(model, "ancrages", False) and ancrages else None
    voisin_ancrage = torch.zeros(88, len(zone), dtype=torch.bool)       # hauteurs à un demi-ton d'un ancrage
    for c in np.flatnonzero(force_ten.any(dim=0).numpy()):
        present = torch.zeros(12, dtype=torch.bool)
        present[CLASSE[force_ten[:, c]]] = True
        voisin_ancrage[:, c] = _voisines(present)[CLASSE] & ~force_ten[:, c]
    met, val = metrique[None].repeat(N, 1, 1), valide[None].repeat(N, 1)
    mesures = hidden_measures(metrique, zone) if densite is not None else []
    assert densite is None or len(densite) == len(mesures), \
        f"densite : {len(mesures)} nombre(s) attendu(s), un par mesure touchée par la zone"
    regle = permis = torch.zeros(len(zone), dtype=torch.bool)
    if rythme is not None:
        assert colonne == "une_par_une", "rythme : mode une_par_une seulement"
        regle, permis = rhythm_columns(x, metrique, valide, zone, rythme)
    silence = regle & ~permis                                            # instants muets imposés par le rythme

    fait = 0
    for n_col in reveal_schedule(len(colonnes), n_passes or len(colonnes)):
        logits = model(grille.to(device), cache.to(device), met.to(device), val.to(device),
                       None if calque is None else calque.to(device)).cpu()
        l_att = logits[:, 0] / temperature                                # [N, 88, L]
        l_att[:, :, silence] = -1e4                                      # rythme : pas d'attaque ici
        for j, cols_j in enumerate(mesures):                             # densité voulue (étape 8)
            for v in range(N):
                reste = cols_j & cache[v]
                if not reste.any():
                    continue
                ecrit = int(grille[v, 0][:, cols_j & ~cache[v]].sum())
                a_venir = int(force_att[:, reste].sum())
                libres = ~(bloque | force_ten)[:, reste]                 # cases où le tirage peut placer
                budget = max(densite[j] - ecrit - a_venir, 0)
                cases = l_att[v][:, reste]
                s = density_shift(cases[libres], budget) if budget > 0 else -30.0
                l_att[v][:, reste] = cases + s
        p_att = torch.sigmoid(l_att)
        p_ten = torch.sigmoid(logits[:, 1])
        attaque = torch.bernoulli(p_att, generator=g).to(torch.uint8)
        if tenue == "tirage":
            ten = torch.bernoulli(p_ten, generator=g).to(torch.uint8)
        else:
            ten = (p_ten > seuil_tenue).to(torch.uint8)
        for v in range(N):
            cols = ordres[v][fait:fait + n_col]
            if colonne == "une_par_une":
                for c in cols:
                    ten[v][voisin_ancrage[:, c], c] = 0                 # pas de tenue qui frotte avec un ancrage
                    avant = grille[v, 1, :, c - 1].bool() if c > 0 else torch.zeros(88, dtype=torch.bool)
                    sonne = (ten[v][:, c].bool() & avant) | force_ten[:, c]  # tenues + ancrages
                    n = max(int(attaque[v][:, c].sum()) - int(force_att[:, c].sum()), 0)
                    if permis[c] and not force_att[:, c].any():
                        n = max(n, 1)                                    # rythme : au moins une note ici
                    p = p_att[v][:, c] * ~(bloque[:, c] | force_ten[:, c])
                    choisi = choose_column(p, n, sonne, g)
                    if permis[c] and not (choisi.any() or force_att[:, c].any()):
                        choisi = choose_column(p, 1, torch.zeros(88, dtype=torch.bool), g)  # rythme d'abord
                    attaque[v][:, c] = choisi.to(torch.uint8)
            if ancrages:
                attaque[v] = (attaque[v].bool() & ~bloque | force_att).to(torch.uint8)
                ten[v] = (ten[v].bool() | force_ten).to(torch.uint8)
            grille[v, 0, :, cols] = attaque[v][:, cols]
            grille[v, 1, :, cols] = ten[v][:, cols] | attaque[v][:, cols]
            cache[v, cols] = False
        fait += n_col
    return clean_holds(grille, zone)


## Cases des ancrages : attaques imposées, tenues imposées, attaques interdites (même hauteur pendant la note)
def anchor_cells(ancrages, zone):
    """ancrages : liste de (hauteur MIDI, colonne, durée) ; zone : [L] bool.
    Renvoie trois [88, L] bool : force_att, force_ten, bloque."""
    zone = np.asarray(zone, dtype=bool)
    L = len(zone)
    force_att = torch.zeros(88, L, dtype=torch.bool)
    force_ten = torch.zeros(88, L, dtype=torch.bool)
    bloque = torch.zeros(88, L, dtype=torch.bool)
    for hauteur, c, d in ancrages:
        q = int(hauteur) - PITCH_MIN
        assert 0 <= q < 88 and zone[c] and d >= 1, f"ancrage hors zone ou hors clavier : {(hauteur, c, d)}"
        fin = c + 1
        while fin < min(c + d, L) and zone[fin]:          # la tenue s'arrête à la fin de la zone
            fin += 1
        force_att[q, c] = True
        force_ten[q, c:fin] = True
        bloque[q, c + 1:fin] = True
    return force_att, force_ten, bloque


## Part des attaques communes à deux grilles dans la zone : 2|A ∩ B| / (|A| + |B|)
## (1 = mêmes attaques, 0 = aucune en commun)
## exclure : [88, L] bool facultatif, cases non comptées (par ex. les ancrages)
def shared_attacks(a, b, zone, exclure=None):
    zone = torch.as_tensor(np.asarray(zone, dtype=bool))
    A, B = a[0].bool(), b[0].bool()
    if exclure is not None:
        A, B = A & ~exclure, B & ~exclure
    A, B = A[:, zone], B[:, zone]
    total = int(A.sum() + B.sum())
    return 2 * int((A & B).sum()) / total if total else 1.0


## Temps d'une fenêtre, prêts pour grid_to_midi : le premier temps porte le chiffrage et l'armure en vigueur
def window_beats(piece, debut, fin, cases_par_temps):
    S = cases_par_temps
    beats = read_annotations(score_paths(piece["row"])[1])
    d0 = first_downbeat(beats)
    a, b = d0 + debut // S, d0 + fin // S
    sig = next((t["timesig"] for t in reversed(beats[:a + 1]) if t["timesig"] is not None), None)
    cle = next((t["key"] for t in reversed(beats[:a + 1]) if t["key"] is not None), None)
    fenetre = [dict(t) for t in beats[a:b]]
    fenetre[0]["timesig"], fenetre[0]["key"] = sig, cle
    return fenetre


## MIDI de la fenêtre entière (contexte + zone remplie), lisible dans MuseScore
def window_to_midi(grille, piece, debut, fin, cases_par_temps, path):
    n = fin - debut
    g = np.asarray(grille)[:, :, :n]
    grid_to_midi(g, window_beats(piece, debut, fin, cases_par_temps), cases_par_temps, path)


## Grilles d'une même fenêtre mises bout à bout, séparées par des mesures vides.
## La mesure vide a la longueur de la première mesure de la fenêtre et redit son chiffrage ;
## chaque morceau redit le chiffrage et l'armure de la fenêtre (porté par son premier temps).
def chain_grids(grilles, beats, cases_par_temps, mesures_vides=2):
    """grilles : liste de [2, 88, n] (n = len(beats) * S) ; renvoie (grille [2, 88, total], temps)."""
    S = cases_par_temps
    m = next((j for j in range(1, len(beats)) if beats[j]["type"] == "db"), len(beats))
    mesure = [dict(b, timesig=beats[0]["timesig"] if j == 0 else None, key=None)
              for j, b in enumerate(beats[:m])]
    vide_temps = [dict(b) for _ in range(mesures_vides) for b in mesure]
    vide = np.zeros((2, 88, len(vide_temps) * S), dtype=np.uint8)
    morceaux, temps = [], []
    for i, g in enumerate(grilles):
        if i:
            morceaux.append(vide)
            temps += [dict(b) for b in vide_temps]
        morceaux.append(np.asarray(g, dtype=np.uint8))
        temps += [dict(b) for b in beats]
    return np.concatenate(morceaux, axis=2), temps


## Notation pour la partition : les notes de la zone d'une variante sont alignées sur le vocabulaire rythmique de
## l'original de la fenêtre (positions d'attaque dans le temps et durées qui y apparaissent). Le contexte est inchangé.
def quantize_to_reference(grille, x, zone, cases_par_temps):
    """grille, x : [2, 88, L] ; zone : [L] bool. Renvoie une nouvelle grille [2, 88, L] uint8."""
    S = cases_par_temps
    g, x = np.asarray(grille), np.asarray(x)
    zone = np.asarray(zone, dtype=bool)
    ref = grid_to_notes(x)
    positions = sorted({a % S for _, a, _ in ref}) or [0]
    durees = sorted({b - a for _, a, b in ref}) or [S]
    sortie = g.copy()
    sortie[:, :, zone] = 0
    for h, a, b in grid_to_notes(g):
        if not zone[a]:
            continue
        temps, r = divmod(a, S)
        cand = [temps * S + p for p in positions] + [(temps + 1) * S + positions[0]]
        a2 = min(cand, key=lambda c: abs(c - a))
        d2 = min(durees, key=lambda d: abs(d - (b - a)))
        if a2 >= len(zone) or not zone[a2]:
            continue
        ligne = h - PITCH_MIN                                   # grid_to_notes donne la hauteur MIDI
        fin = a2 + 1
        while fin < min(a2 + d2, len(zone)) and zone[fin] and not sortie[0, ligne, fin]:
            fin += 1
        sortie[0, ligne, a2] = 1
        sortie[1, ligne, a2:fin] = 1
    return sortie


## Hauteur qui sépare les deux mains : deux groupes de hauteurs (k-moyennes à 2 centres) sur l'original
def hand_split(x):
    hauteurs = np.flatnonzero(np.asarray(x)[0].any(axis=1)) + PITCH_MIN
    if len(hauteurs) < 2:
        return 60
    notes = np.repeat(np.arange(88) + PITCH_MIN, np.asarray(x)[0].sum(axis=1).astype(int))
    bas, haut = float(notes.min()), float(notes.max())
    for _ in range(20):
        coupe = (bas + haut) / 2
        bas, haut = notes[notes < coupe].mean(), notes[notes >= coupe].mean()
    return int(np.ceil((bas + haut) / 2))


## Un seul MIDI : l'original (contexte + vraie zone) puis chaque variante, 2 mesures vides entre deux.
## partition=True : deux pistes (mains) et rythmes des variantes alignés sur l'original, pour MuseScore.
def variants_to_midi(x, variantes, piece, debut, fin, cases_par_temps, path, mesures_vides=2,
                     partition=False, zone=None):
    n = fin - debut
    S = cases_par_temps
    variantes = [np.asarray(v)[:, :, :n] for v in variantes]
    separation = None
    if partition:
        assert zone is not None, "partition=True demande la zone cachée"
        zone = np.asarray(zone, dtype=bool)[:n]
        variantes = [quantize_to_reference(v, np.asarray(x)[:, :, :n], zone, S) for v in variantes]
        separation = hand_split(np.asarray(x)[:, :, :n])
    grilles = [np.asarray(x)[:, :, :n]] + variantes
    beats = window_beats(piece, debut, fin, cases_par_temps)
    assert len(beats) * cases_par_temps == n
    grille, temps = chain_grids(grilles, beats, cases_par_temps, mesures_vides)
    grid_to_midi(grille, temps, cases_par_temps, path, separation=separation)


## Image : l'original puis les variantes, zone cachée en rouge, barres de mesure en bleu,
## ancrages (étape 7) entourés en vert
def plot_variants(x, variantes, masque, valide, barres, cases_par_temps, titres=None, path=None,
                  ancrages=None):
    import matplotlib.pyplot as plt

    S = cases_par_temps
    n = int(valide.sum())
    zone = (masque & valide).numpy() if torch.is_tensor(masque) else masque & valide
    grilles = [np.asarray(x)] + [np.asarray(v) for v in variantes]
    titres = titres or ["original"] + [f"variante {i + 1}" for i in range(len(variantes))]
    # hauteurs affichées : celles qui servent dans la fenêtre, avec une marge
    utiles = np.flatnonzero(np.any([g[1, :, :n].any(axis=1) for g in grilles], axis=0))
    bas = max(PITCH_MIN, int(utiles.min()) + PITCH_MIN - 3) if len(utiles) else PITCH_MIN
    haut = min(PITCH_MAX, int(utiles.max()) + PITCH_MIN + 3) if len(utiles) else PITCH_MAX

    fig, ax = plt.subplots(len(grilles), 1, figsize=(12, 2.4 * len(grilles)), sharex=True)
    for a, g, t in zip(np.atleast_1d(ax), grilles, titres):
        a.imshow((g[1] + g[0])[bas - PITCH_MIN:haut - PITCH_MIN + 1, :n], origin="lower",
                 aspect="auto", cmap="Greys", interpolation="nearest",
                 extent=[0, n / S, bas - 0.5, haut + 0.5])
        for c in np.flatnonzero(zone):
            a.axvspan(c / S, (c + 1) / S, color="tab:red", alpha=0.12, lw=0)
        for c in barres:
            a.axvline(c / S, color="tab:blue", lw=0.8)
        for h, c, _ in ancrages or []:
            a.plot((c + 0.5) / S, h, "o", ms=9, mfc="none", mec="tab:green", mew=1.5)
        a.set_title(t, fontsize=9)
        a.set_ylabel("hauteur")
    np.atleast_1d(ax)[-1].set_xlabel("temps")
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=120, bbox_inches="tight")
    return fig
