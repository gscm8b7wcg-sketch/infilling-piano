# %% Démarrage : transformer (modèle de référence), fenêtres de validation à contexte des deux côtés
import matplotlib.pyplot as plt
import numpy as np
import torch

from infilling.data import ROOT, output_dir
from infilling.evaluate import MESURES, variant_measures
from infilling.model import build_model, load_model_config
from infilling.sampling import plot_variants, sample_variants, shared_attacks, variants_to_midi
from infilling.train import context_windows, load_config, load_corpus, make_loaders, run_name

S = load_config("representation.json")["cases_par_temps"]
F = load_config("fenetres.json")
E = load_config("entrainement.json")
NOM = run_name(load_model_config("modele_transformer.json"), E)       # transformer_l192_c4_s0_t6
TIRAGES = {"indépendant": {"colonne": "independante"},                # étape 6 : pile ou face par hauteur
           "une par une": {"colonne": "une_par_une"}}                 # étape 6b : notes choisies une par une

pieces = load_corpus(S, F)
_, val_loader = make_loaders(pieces, S, F, E)
val_ds = val_loader.dataset
ck = torch.load(ROOT / "checkpoints" / f"{NOM}.pt", map_location="cpu")
model = build_model(ck["config_modele"])
model.load_state_dict(ck["modele"])
model.eval()
ks = context_windows(val_ds)
print(f"{NOM} (époque {ck['epoque']}) | fenêtres à contexte des deux côtés : {len(ks)}")

# %% Une colonne vue de près : ce que le réseau propose, ce que chaque tirage en fait (fenêtre 25)
k = 25
x, masque, metrique, valide = val_ds[k]
zone = (masque & valide).numpy()
with torch.no_grad():
    p = torch.sigmoid(model(x[None], masque[None], metrique[None], valide[None]))[0, 0]
col = int(np.flatnonzero(zone)[np.argmax(p[:, zone].sum(0).numpy())])   # colonne où le réseau attend le plus de notes
haut = torch.argsort(p[:, col], descending=True)[:8]
print(f"colonne {col} : notes attendues {p[:, col].sum():.2f} | vraies attaques (MIDI) "
      f"{(np.flatnonzero(x[0][:, col]) + 21).tolist()}")
print("8 hauteurs les plus probables (MIDI : probabilité) :",
      ", ".join(f"{int(h) + 21} : {p[h, col]:.2f}" for h in haut))
for nom, r in TIRAGES.items():
    v = sample_variants(model, x, masque, metrique, valide, n_variantes=8, graine=0, **r)
    print(f"{nom:12s} : notes tirées dans cette colonne pour 8 variantes "
          f"{[(np.flatnonzero(vv[0][:, col]) + 21).tolist() for vv in v]}")

# %% Mesures sur 150 fenêtres : l'original, puis les deux tirages (≈ 6 min)
# attaques : nombre moyen dans la zone | rythme : ressemblance avec la mesure visible la plus proche
# hors contexte, frottement, demi-ton voisin : parts des attaques (plus bas = mieux)
# accords barre / temps / entre : part des colonnes jouées qui sont des accords, selon la place dans la mesure
# graves : notes d'accord sous le do central | accord après accord : accords qui se suivent
choix = np.random.default_rng(0).choice(ks, 150, replace=False)
mesures = variant_measures({nom: model for nom in TIRAGES}, val_ds, choix, reglages=TIRAGES)
print(f"{'':14s}" + "".join(f"{m:>11s}" if len(m) <= 11 else f"{m[:10] + '.':>11s}" for m in MESURES))
for cle, d in mesures.items():
    print(f"{cle:14s}" + "".join(f"{d[m]:11.3f}" for m in MESURES))

# %% Écoute : fenêtres 25, 31, 36 avec le nouveau tirage ; image et MIDI bout à bout (original puis 4 variantes)
for k in (25, 31, 36):
    x, masque, metrique, valide = val_ds[k]
    i, debut, fin = val_ds.index[k]
    piece = val_ds.pieces[i]
    zone = (masque & valide).numpy()
    barres = np.flatnonzero(metrique[0].numpy())
    dossier = output_dir(NOM, f"fenetre_{k:03d}")
    variantes = sample_variants(model, x, masque, metrique, valide, n_variantes=4, graine=0,
                                **TIRAGES["une par une"])
    print(f"fenêtre {k} : attaques {[int(v[0][:, zone].sum()) for v in variantes]} "
          f"(vraies {int(x[0][:, zone].sum())}) | communes avec l'original "
          f"{[round(shared_attacks(v, x, zone), 2) for v in variantes]}")
    plot_variants(x, variantes, masque, valide, barres, S, path=dossier / "variantes_une_par_une.png")
    plt.close()
    variants_to_midi(x, variantes, piece, debut, fin, S, dossier / "variantes_une_par_une_bout_a_bout.mid")
print(f"images et MIDI dans data/sorties/{NOM}/fenetre_<k>/ (fichiers *_une_par_une*)")
