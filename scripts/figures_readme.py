"""Partitions des figures 1 à 3 du README (MusicXML, à ouvrir dans MuseScore puis exporter en PNG).

Fugue en ré mineur BWV 875, fenêtre de validation 31 (mesures 2 à 5, mesure 3 cachée), modèle retenu, graine 0.
Contexte : la vraie partition de Bach ; mesure cachée : les notes de chaque variante (en bleu).
Demande music21 : pip install -e ".[figures]".
"""
import warnings

import numpy as np
import torch

from infilling.asap import read_annotations, score_paths
from infilling.data import ROOT, output_dir
from infilling.model import build_model
from infilling.representation import first_downbeat
from infilling.sampling import sample_variants
from infilling.score import variants_to_musicxml
from infilling.train import load_config, load_corpus, make_loaders

warnings.simplefilter("ignore")
S = load_config("representation.json")["cases_par_temps"]
F = load_config("fenetres.json")
E = load_config("entrainement.json")
NOM, K = "transformer_l192_c4_s0_t6_a", 31

_, val_loader = make_loaders(load_corpus(S, F), S, F, E)
ds = val_loader.dataset
ck = torch.load(ROOT / "checkpoints" / f"{NOM}.pt", map_location="cpu")
modele = build_model(ck["config_modele"])
modele.load_state_dict(ck["modele"])
modele.eval()

x, masque, metrique, valide = ds[K]
i, debut, fin = ds.index[K]
piece = ds.pieces[i]
zone = (masque & valide).numpy()
cols = np.flatnonzero(zone)

# numéros de mesure de la partition : on compte les débuts de mesure depuis le premier, avant chaque colonne
beats = read_annotations(score_paths(piece["row"])[1])
d0 = first_downbeat(beats)
def numero(colonne):
    return sum(b["type"] == "db" for b in beats[d0:d0 + (debut + colonne) // S + 1])
premiere, cachee = numero(0), numero(cols[0])
print(f"{piece['row']['title']} : mesures {premiere} à {premiere + 3}, mesure {cachee} cachée")

D = output_dir("figures_readme")
commun = dict(piece=piece, premiere_mesure=premiere, mesure_cachee=cachee, debut_cachee=cols[0],
              fin_cachee=cols[-1] + 1, zone=zone, cases_par_temps=S)

variants_to_musicxml(x, [], ["Bach, fugue BWV 875, mesures 2 à 5 : la deuxième mesure (en bleu) est cachée"],
                     path=D / "figure_1_tache_bwv875.musicxml", marquer_original=True, **commun)

ind = sample_variants(modele, x, masque, metrique, valide, n_variantes=4, graine=0, colonne="independante")[2]
upu = sample_variants(modele, x, masque, metrique, valide, n_variantes=4, graine=0, colonne="une_par_une")[2]
variants_to_musicxml(x, [ind, upu], ["Original", "Notes tirées chacune de leur côté", "Notes choisies une par une"],
                     path=D / "figure_2_dissonances_bwv875.musicxml", **commun)

libre = sample_variants(modele, x, masque, metrique, valide, n_variantes=1, graine=0)[0]
ryt = sample_variants(modele, x, masque, metrique, valide, n_variantes=3, graine=0, rythme=[4])
variants_to_musicxml(x, [libre, ryt[0], ryt[1]],
                     ["Original", "Variante libre", "Rythme de la dernière mesure (1)", "Rythme de la dernière mesure (2)"],
                     path=D / "figure_3_rythme_bwv875.musicxml", **commun)
print("écrits dans", D)
