### Tirage de variantes de la zone cachée (étape 6)
import numpy as np
import torch

from infilling.asap import read_annotations, score_paths
from infilling.representation import PITCH_MAX, PITCH_MIN, first_downbeat, grid_to_midi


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


@torch.no_grad()
def sample_variants(model, x, masque, metrique, valide, n_variantes=4, n_passes=None,
                    temperature=1.0, tenue="tirage", seuil_tenue=0.5, colonne="une_par_une",
                    ancrages=None, graine=0):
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

    fait = 0
    for n_col in reveal_schedule(len(colonnes), n_passes or len(colonnes)):
        logits = model(grille.to(device), cache.to(device), met.to(device), val.to(device),
                       None if calque is None else calque.to(device)).cpu()
        p_att = torch.sigmoid(logits[:, 0] / temperature)                # [N, 88, L]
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
                    p = p_att[v][:, c] * ~(bloque[:, c] | force_ten[:, c])
                    attaque[v][:, c] = choose_column(p, n, sonne, g).to(torch.uint8)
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


## Un seul MIDI : l'original (contexte + vraie zone) puis chaque variante, 2 mesures vides entre deux
def variants_to_midi(x, variantes, piece, debut, fin, cases_par_temps, path, mesures_vides=2):
    n = fin - debut
    grilles = [np.asarray(x)[:, :, :n]] + [np.asarray(v)[:, :, :n] for v in variantes]
    beats = window_beats(piece, debut, fin, cases_par_temps)
    assert len(beats) * cases_par_temps == n
    grille, temps = chain_grids(grilles, beats, cases_par_temps, mesures_vides)
    grid_to_midi(grille, temps, cases_par_temps, path)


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
