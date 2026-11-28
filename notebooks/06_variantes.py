# %% Démarrage : configs, fenêtres de validation (masques fixes), meilleur modèle sur le CPU
import time

import matplotlib.pyplot as plt
import numpy as np
import torch

from infilling.data import ROOT, output_dir
from infilling.model import build_model, load_model_config
from infilling.sampling import plot_variants, sample_variants, shared_attacks, variants_to_midi
from infilling.train import load_config, load_corpus, make_loaders, run_name

S = load_config("representation.json")["cases_par_temps"]
F = load_config("fenetres.json")
M = load_model_config("modele_transformer.json")       # modèle de référence depuis l'étape 5c
E = load_config("entrainement.json")
NOM = run_name(M, E)                                   # "transformer_l192_c4_s0_t6"

pieces = load_corpus(S, F)
_, val_loader = make_loaders(pieces, S, F, E)          # mêmes masques de validation que la run
val_ds = val_loader.dataset

ck = torch.load(ROOT / "checkpoints" / f"{NOM}.pt", map_location="cpu")
model = build_model(ck["config_modele"])
model.load_state_dict(ck["modele"])
model.eval()


def zone_d_un_bloc(k, au_moins=48):
    """True si la zone cachée de la fenêtre k est un seul bloc d'au moins `au_moins` colonnes."""
    _, masque, _, valide = val_ds[k]
    z = np.flatnonzero((masque & valide).numpy())
    return len(z) >= au_moins and z[-1] - z[0] + 1 == len(z)


blocs = [k for k in range(len(val_ds)) if zone_d_un_bloc(k)]
print(f"modèle de l'époque {ck['epoque']} | fenêtres de validation : {len(val_ds)} | "
      f"dont zone d'un seul bloc >= 48 colonnes : {len(blocs)}")

# %% Une fenêtre : ce que le réseau doit compléter
k = 31                                                 # Bach, fugue BWV 875 : la 2e mesure est cachée
DOSSIER = output_dir(NOM, f"fenetre_{k:03d}")           # data/sorties/<modèle>/fenetre_031/
x, masque, metrique, valide = val_ds[k]
i, debut, fin = val_ds.index[k]
piece = val_ds.pieces[i]
row = piece["row"]
zone = (masque & valide).numpy()
barres = np.flatnonzero(metrique[0].numpy())
cols = np.flatnonzero(zone)

print(f"{row['composer']} {row['title']} | colonnes {debut}-{fin} de la pièce | "
      f"{int(valide.sum())} colonnes réelles ({int(valide.sum()) // S} temps)")
print(f"zone cachée : colonnes {cols[0]}-{cols[-1]} de la fenêtre ({len(cols)} colonnes) | "
      f"débuts de mesure : {barres.tolist()}")
print(f"vraies attaques dans la zone : {int(x[0][:, zone].sum())}")

# %% Ce que voit le réseau au départ : probabilités dans la zone, avant tout tirage
with torch.no_grad():
    proba = torch.sigmoid(model(x[None], masque[None], metrique[None], valide[None]))[0]
p_att, p_ten = proba[0][:, zone], proba[1][:, zone]    # [88, colonnes de la zone]
print(f"attaques attendues (somme des probabilités) : {p_att.sum():.1f}")
print(f"cases à p(attaque) > 0,5 : {int((p_att > 0.5).sum())} | entre 0,05 et 0,5 : "
      f"{int(((p_att > 0.05) & (p_att <= 0.5)).sum())}")
print(f"tenue attendue : {p_ten.sum():.0f} cases (vraies : {int(x[1][:, zone].sum())})")

# %% Quatre variantes avec le réglage retenu : une colonne par passe, ordre aléatoire, tenue tirée
t0 = time.time()
variantes = sample_variants(model, x, masque, metrique, valide, n_variantes=4, graine=0)
print(f"forme : {tuple(variantes.shape)} | durée : {time.time() - t0:.1f} s")

for n, v in enumerate(variantes):
    print(f"variante {n + 1} : {int(v[0][:, zone].sum())} attaques | communes avec l'original "
          f"{shared_attacks(v, x, zone):.2f}")
communes = [shared_attacks(variantes[a], variantes[b], zone) for a in range(4) for b in range(a + 1, 4)]
print(f"attaques communes entre deux variantes (moyenne des 6 paires) : {np.mean(communes):.2f}")

plot_variants(x, variantes, masque, valide, barres, S,
              path=DOSSIER / "variantes.png")
plt.show()

# %% Comparaison avec le réglage de départ : une seule passe, tenue au seuil 0,5
une_passe = sample_variants(model, x, masque, metrique, valide, n_variantes=4, n_passes=1,
                            tenue="seuil", colonne="independante", graine=0)
plot_variants(x, une_passe, masque, valide, barres, S,
              titres=["original"] + [f"une passe, tenue au seuil : variante {n + 1}" for n in range(4)],
              path=DOSSIER / "une_passe.png")
plt.show()

# %% MIDI pour MuseScore : la fenêtre entière, l'original puis les variantes bout à bout (2 mesures vides entre deux)
mesures = [m for m in range(len(barres)) if zone[barres[m]]]
print(f"zone cachée = mesure(s) {[m + 1 for m in mesures]} sur {len(barres)} de la fenêtre")
variants_to_midi(x, variantes, piece, debut, fin, S, DOSSIER / "variantes_bout_a_bout.mid")
print("écrit dans", DOSSIER)

# %% Chiffres sur 60 fenêtres de validation (zone d'un seul bloc), 4 variantes chacune (≈ 1 min)
choix = np.random.default_rng(0).choice(blocs, 60, replace=False)


def chiffres(grille, zone):
    """Attaques, secondes frottées par attaque, durée moyenne des notes qui commencent dans la zone."""
    from infilling.representation import grid_to_notes
    A = grille[0][:, zone].bool()
    n = int(A.sum())
    z0, z1 = np.flatnonzero(zone)[[0, -1]]
    durees = [b - a for _, a, b in grid_to_notes(np.asarray(grille)) if z0 <= a <= z1]
    secondes = int((A[1:] & A[:-1]).sum()) / n if n else 0.0
    return n, secondes, np.mean(durees) if durees else 0.0


reglages = {"une passe, tenue au seuil": dict(n_passes=1, tenue="seuil", colonne="independante"),
            "une colonne par passe, tenue tirée": dict()}
lignes = {"original": []} | {nom: [] for nom in reglages}
for kk in choix:
    xx, mm, me, va = val_ds[kk]
    zz = (mm & va).numpy()
    lignes["original"].append(chiffres(xx, zz))
    for nom, r in reglages.items():
        vv = sample_variants(model, xx, mm, me, va, n_variantes=4, graine=int(kk), **r)
        lignes[nom] += [chiffres(v, zz) for v in vv]
for nom, l in lignes.items():
    a, s, d = np.mean(l, axis=0)
    print(f"{nom:36s} : attaques {a:5.1f} | secondes par attaque {s:.3f} | durée moyenne {d:.1f} cases")
