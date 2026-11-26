### Fentres de mesures et masque pour l'apprentissage du modèle
import warnings

import numpy as np

from infilling.asap import score_paths, read_annotations
from infilling.representation import (PITCH_MIN, PITCH_MAX, N_PITCHES,
                                      first_downbeat, quantize_notes, notes_to_grid)


def load_piece(row, cases_par_temps):
    S = cases_par_temps
    midi_path, ann_path = score_paths(row)
    beats = read_annotations(ann_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        notes, T = quantize_notes(midi_path, beats, S)
    grid, _ = notes_to_grid(notes, T)

    d0 = first_downbeat(beats)
    types = [b["type"] for b in beats[d0:]]                 # un type par temps de la grille
    debuts_mesure = [j * S for j, t in enumerate(types) if t == "db"]
    return {
        "row": row,
        "grid": grid,
        "T": T,
        "debuts_mesure": debuts_mesure + [T],               # T ferme la dernière mesure
        "temps_incertain": np.array([t == "bR" for t in types]),
    }


def list_windows(piece, cases_par_temps, n_mesures=4, max_temps=16):
    S = cases_par_temps
    bornes = piece["debuts_mesure"]
    fenetres = []
    ecartees = {"trop_longues": 0, "incertaines": 0}
    for m in range(len(bornes) - n_mesures):
        a, b = bornes[m], bornes[m + n_mesures]
        if b - a > max_temps * S:
            ecartees["trop_longues"] += 1
        elif piece["temps_incertain"][a // S: b // S].any():
            ecartees["incertaines"] += 1
        else:
            fenetres.append((a, b))
    return fenetres, ecartees

## Decoupe la fenetre et rajoute du vide quand la métrique fait moins de 192 pas sur 4 mesures  
def make_window(piece, debut, fin, cases_par_temps, max_temps=16):
    S = cases_par_temps
    L = max_temps * S
    n = fin - debut
    x = np.zeros((2, N_PITCHES, L), dtype=np.uint8)
    x[:, :, :n] = piece["grid"][:, :, debut:fin]

    barres = [c - debut for c in piece["debuts_mesure"] if debut <= c < fin]
    metrique = np.zeros((2, L), dtype=np.uint8)
    metrique[0, barres] = 1
    metrique[1, 0:n:S] = 1

    valide = np.zeros(L, dtype=bool)
    valide[:n] = True
    return x, metrique, valide, barres


## Masque 1 ou 2 mesures par mesure
def random_mask(barres, n, rng, p_partiel=0.5, L=192):
    bornes = barres + [n]                       # débuts des mesures + fin de la fenêtre
    k = int(rng.integers(1, 3))                 # 1 ou 2 mesures
    m = int(rng.integers(0, len(barres) - k + 1))
    a, b = bornes[m], bornes[m + k]

    masque = np.zeros(L, dtype=bool)
    masque[a:b] = True
    if rng.random() < p_partiel:
        part_visible = rng.random()
        visible = rng.random(b - a) < part_visible
        masque[a:b][visible] = False
    return masque

## Note en noir, zone cahée en rouge, remplissage en bleu
def plot_window(x, masque, valide, barres, cases_par_temps, titre="", path=None):
    import matplotlib.pyplot as plt

    S = cases_par_temps
    L = x.shape[2]
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.imshow(x[1] + x[0], origin="lower", aspect="auto", cmap="Greys", interpolation="nearest",
              extent=[0, L / S, PITCH_MIN - 0.5, PITCH_MAX + 0.5])
    for c in np.flatnonzero(masque):
        ax.axvspan(c / S, (c + 1) / S, color="tab:red", alpha=0.2, lw=0)
    ax.axvspan(valide.sum() / S, L / S, color="tab:blue", alpha=0.1, lw=0)
    for c in barres:
        ax.axvline(c / S, color="tab:blue", lw=0.8)
    ax.set_xlabel("temps")
    ax.set_ylabel("hauteur MIDI")
    ax.set_title(titre, fontsize=9)
    if path is not None:
        fig.savefig(path, dpi=120, bbox_inches="tight")
    return fig


