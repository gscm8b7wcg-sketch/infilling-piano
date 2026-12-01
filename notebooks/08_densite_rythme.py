# %% Démarrage (étape 8 : densité, puis rythme d'une mesure) : le transformer à calque d'ancrages (étape 7), fenêtres de validation à masques fixes
import json

import matplotlib.pyplot as plt
import numpy as np
import torch

from infilling.data import ROOT, output_dir
from infilling.evaluate import density_targets, variant_measures
from infilling.model import build_model, load_model_config
from infilling.sampling import hidden_measures, plot_variants, rhythm_columns, sample_variants, variants_to_midi
from infilling.train import context_windows, load_config, load_corpus, make_loaders, run_name

S = load_config("representation.json")["cases_par_temps"]
F = load_config("fenetres.json")
E = load_config("entrainement.json")
NOM = run_name(load_model_config("modele_transformer_ancrages.json"), E)     # transformer_l192_c4_s0_t6_a

pieces = load_corpus(S, F)
_, val_loader = make_loaders(pieces, S, F, E)
val_ds = val_loader.dataset
ck = torch.load(ROOT / "checkpoints" / f"{NOM}.pt", map_location="cpu")
modele = build_model(ck["config_modele"])
modele.load_state_dict(ck["modele"])
modele.eval()
print(f"{NOM} | meilleur modèle : époque {ck['epoque']}")
ks = context_windows(val_ds)
choix = np.random.default_rng(0).choice(ks, 150, replace=False)              # les 150 fenêtres de l'étape 7

# %% Fenêtre 31 : une variante libre, puis une variante par densité voulue (×0,5, ×1, ×1,5 les vraies attaques)
k = 31
x, masque, metrique, valide = val_ds[k]
i, debut, fin = val_ds.index[k]
piece = val_ds.pieces[i]
zone = (masque & valide).numpy()
barres = np.flatnonzero(metrique[0].numpy())
mesures = hidden_measures(metrique, zone)
DOSSIER = output_dir(NOM, f"fenetre_{k:03d}")

reglages = {"libre": None}
for f in (0.5, 1.0, 1.5):
    reglages[f"×{f:g}"] = density_targets(x, mesures, f)
print(f"vraies attaques par mesure cachée : {density_targets(x, mesures, 1.0)}")
variantes = []
for nom, densite in reglages.items():
    v = sample_variants(modele, x, masque, metrique, valide, n_variantes=1, graine=0, densite=densite)[0]
    variantes.append(v)
    obtenu = [int(v[0][:, cols].sum()) for cols in mesures]
    print(f"{nom:6s} : voulu {densite} | obtenu {obtenu}")

plot_variants(x, variantes, masque, valide, barres, S,
              titres=["original"] + [f"densité {nom}" for nom in reglages],
              path=DOSSIER / "variantes_densite.png")
plt.show()
# un seul MIDI : original, libre, ×0,5, ×1, ×1,5 (2 mesures vides entre deux)
variants_to_midi(x, variantes, piece, debut, fin, S, DOSSIER / "variantes_densite_bout_a_bout.mid")
print("écrits dans", DOSSIER)

# %% Densité voulue contre obtenue, et ce que la densité change à la musique : 150 fenêtres, 4 variantes (≈ 7 min)
# densité / voulue : attaques obtenues / voulues (1 = respecté) ; écart par mesure : |obtenues − voulues| moyen
# libre : le réseau choisit (comparé au vrai nombre de notes de l'original)
colonnes = ["densité / voulue", "écart par mesure", "attaques", "communes", "rythme", "hors contexte",
            "frottement", "accords entre"]
print(f"{'':10s}" + "".join(f"{c:>17s}" for c in colonnes))
for f in (None, 0.5, 1.0, 1.5):
    r = variant_measures({"m": modele}, val_ds, choix, facteur_densite=f)
    if f is None:
        print(f"{'original':10s}" + "".join(f"{r['original'][c]:17.3f}" for c in colonnes))
    nom = "libre" if f is None else f"×{f:g}"
    print(f"{nom:10s}" + "".join(f"{r['m'][c]:17.3f}" for c in colonnes))

# %% Fenêtre 31 : rythme d'une mesure. La mesure 2 est cachée ; rythme de la mesure 1 (croches), puis de la mesure 4 (doubles croches)
reglages = {"libre": (None, 1), "rythme de la mesure 1": ([1], 1), "rythme de la mesure 4": ([4], 3)}
variantes, titres = [], []
for nom, (rythme, n) in reglages.items():
    vs = sample_variants(modele, x, masque, metrique, valide, n_variantes=n, graine=0, rythme=rythme)
    for j, v in enumerate(vs):
        variantes.append(v)
        titres.append(nom + (f", variante {j + 1}" if n > 1 else ""))
        print(f"{titres[-1]:32s} : {int(v[0][:, zone].sum())} attaques, "
              f"{int(v[0][:, zone].bool().any(dim=0).sum())} instants joués")
for s in (1, 4):
    print(f"instants joués de la mesure {s} : {int(rhythm_columns(x, metrique, valide, zone, [s])[1].sum())}")

plot_variants(x, variantes, masque, valide, barres, S, titres=["original"] + titres,
              path=DOSSIER / "variantes_rythme.png")
plt.show()
# un seul MIDI : original, libre, rythme de la mesure 1, rythme de la mesure 4 (×3)
variants_to_midi(x, variantes, piece, debut, fin, S, DOSSIER / "variantes_rythme_bout_a_bout.mid")
print("écrits dans", DOSSIER)

# %% Rythme de la voisine (précédente si visible, sinon suivante) contre libre : 150 fenêtres, 4 variantes (≈ 4 min)
# respect rythme : instants joués comparés à ceux de la voisine (Dice ; pour l'original : Bach reprend-il déjà la voisine ?)
colonnes = ["respect rythme", "rythme", "attaques", "communes", "hors contexte", "frottement", "accords entre"]
r_libre = variant_measures({"libre": modele}, val_ds, choix)
r_ryt = variant_measures({"rythme voisin": modele}, val_ds, choix, rythme_voisin=True)
print(f"{'':16s}" + "".join(f"{c:>15s}" for c in colonnes))
for nom, d in (("original", r_ryt["original"]), ("libre", r_libre["libre"]),
               ("rythme voisin", r_ryt["rythme voisin"])):
    print(f"{nom:16s}" + "".join(f"{d[c]:15.3f}" for c in colonnes))
