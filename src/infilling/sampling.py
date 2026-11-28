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


@torch.no_grad()
def sample_variants(model, x, masque, metrique, valide, n_variantes=4, n_passes=None,
                    temperature=1.0, tenue="tirage", seuil_tenue=0.5, graine=0):
    """N variantes de la zone cachée d'une fenêtre.

    x [2, 88, L] uint8, masque [L] bool, metrique [2, L], valide [L] bool (une fenêtre, sur le CPU).
    À chaque passe : le réseau lit la fenêtre (colonnes déjà écrites comprises), puis une partie
    des colonnes encore cachées est écrite, dans un ordre aléatoire propre à chaque variante.
    n_passes = None : une colonne par passe (réglage retenu) ; n_passes = 1 : tout en une fois.
    Attaques tirées au hasard (probabilité = sigmoid(logits / température)).
    Tenue : tenue = "tirage" -> tirée au hasard avec sa probabilité (réglage retenu) ;
    tenue = "seuil" -> probabilité de tenue > seuil_tenue.
    Renvoie [N, 2, 88, L] uint8 : les cases visibles sont celles de x, la zone est remplie.
    """
    assert tenue in ("tirage", "seuil")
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
    met, val = metrique[None].repeat(N, 1, 1), valide[None].repeat(N, 1)

    fait = 0
    for n_col in reveal_schedule(len(colonnes), n_passes or len(colonnes)):
        logits = model(grille.to(device), cache.to(device), met.to(device), val.to(device)).cpu()
        p_att = torch.sigmoid(logits[:, 0] / temperature)                # [N, 88, L]
        p_ten = torch.sigmoid(logits[:, 1])
        attaque = torch.bernoulli(p_att, generator=g).to(torch.uint8)
        if tenue == "tirage":
            ten = torch.bernoulli(p_ten, generator=g).to(torch.uint8)
        else:
            ten = (p_ten > seuil_tenue).to(torch.uint8)
        for v in range(N):
            cols = ordres[v][fait:fait + n_col]
            grille[v, 0, :, cols] = attaque[v][:, cols]
            grille[v, 1, :, cols] = ten[v][:, cols] | attaque[v][:, cols]
            cache[v, cols] = False
        fait += n_col
    return clean_holds(grille, zone)


## Part des attaques communes à deux grilles dans la zone : 2|A ∩ B| / (|A| + |B|)
## (1 = mêmes attaques, 0 = aucune en commun)
def shared_attacks(a, b, zone):
    zone = torch.as_tensor(np.asarray(zone, dtype=bool))
    A, B = a[0][:, zone].bool(), b[0][:, zone].bool()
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


## Image : l'original puis les variantes, zone cachée en rouge, barres de mesure en bleu
def plot_variants(x, variantes, masque, valide, barres, cases_par_temps, titres=None, path=None):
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
        a.set_title(t, fontsize=9)
        a.set_ylabel("hauteur")
    np.atleast_1d(ax)[-1].set_xlabel("temps")
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=120, bbox_inches="tight")
    return fig
