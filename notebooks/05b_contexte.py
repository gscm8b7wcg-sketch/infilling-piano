# %% Démarrage : les deux runs (sans et avec transposition), fenêtres de validation à masques fixes
import json

import matplotlib.pyplot as plt
import numpy as np
import torch

from infilling.data import ROOT, output_dir
from infilling.model import build_model, load_model_config
from infilling.sampling import plot_variants, sample_variants, shared_attacks, variants_to_midi
from infilling.train import (context_losses, context_windows, load_config, load_corpus,
                             make_loaders, run_name)

S = load_config("representation.json")["cases_par_temps"]
F = load_config("fenetres.json")
M = load_model_config()
E = load_config("entrainement.json")
NOMS = {"sans transposition": run_name(M, E | {"transposition": 0}),     # gru_l256_c2_s0
        "avec transposition": run_name(M, E)}                            # gru_l256_c2_s0_t6
SORTIES = output_dir(NOMS["avec transposition"])     # data/sorties/gru_l256_c2_s0_t6/

pieces = load_corpus(S, F)
_, val_loader = make_loaders(pieces, S, F, E)           # validation : jamais transposée, masques fixes
val_ds = val_loader.dataset

hist, modeles = {}, {}
for cle, nom in NOMS.items():
    hist[cle] = json.loads((ROOT / "results" / "entrainement" / f"{nom}.json").read_text())["historique"]
    ck = torch.load(ROOT / "checkpoints" / f"{nom}.pt", map_location="cpu")
    modeles[cle] = build_model(ck["config_modele"])
    modeles[cle].load_state_dict(ck["modele"])
    modeles[cle].eval()
    print(f"{cle:20s} : {nom} | {len(hist[cle])} époques | meilleur modèle : époque {ck['epoque']}")

# %% Courbes : perte de validation et F1 des attaques, époque par époque
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for cle, h in hist.items():
    ep = [e["epoque"] for e in h]
    ax[0].plot(ep, [e["perte"] for e in h], "o-", label=f"{cle} (validation)")
    ax[0].plot(ep, [e["perte_train"] for e in h], ".--", label=f"{cle} (train)")
    ax[1].plot(ep, [e["f1_meilleur"] for e in h], "o-", label=cle)
    ax[2].plot(ep, [e["densite"] for e in h], "o-", label=cle)
ax[0].set_title("perte (attaques + tenue)")
ax[1].set_title("F1 des attaques au meilleur seuil (validation)")
ax[2].set_title("densité prédite / vraie")
ax[2].axhline(1.0, color="grey", ls="--")
for a in ax:
    a.set_xlabel("époque")
    a.grid(alpha=0.3)
    a.legend(fontsize=8)
fig.tight_layout()
fig.savefig(SORTIES / f"comparaison_{NOMS['sans transposition']}.png", dpi=120)
plt.show()

for cle, h in hist.items():
    b = min(h, key=lambda e: e["perte"])
    print(f"{cle:20s} : époque {b['epoque']:2d} | validation {b['perte']:.4f} (attaques {b['perte_attaques']:.4f}, "
          f"tenue {b['perte_tenue']:.4f}) | F1 {b['f1_meilleur']:.3f} (seuil {b['meilleur_seuil']:.2f}) | "
          f"densité {b['densite']:.2f}")

# %% Usage du contexte : perte des attaques dans la zone quand on cache en plus le préfixe, le suffixe, les deux
ks = context_windows(val_ds)
print(f"fenêtres de validation à zone d'un bloc avec du contexte des deux côtés : {len(ks)}")
print(f"{'':20s} {'tout':>8s} {'préfixe':>8s} {'suffixe':>8s} {'les deux':>9s} {'apport du contexte':>20s}")
for cle, m in modeles.items():
    r = context_losses(m, val_ds, ks, torch.device("cpu"))
    apport = (r["les_deux"] - r["tout"]) / r["les_deux"]
    print(f"{cle:20s} {r['tout']:8.4f} {r['prefixe']:8.4f} {r['suffixe']:8.4f} {r['les_deux']:9.4f} "
          f"{100 * apport:19.1f} %")

# %% Fenêtre 31 (Bach, fugue BWV 875, mesure 2 cachée) : variantes du nouveau modèle
k = 31                                                # à choisir dans ks (cellule 3)
DOSSIER = output_dir(NOMS["avec transposition"], f"fenetre_{k:03d}")
x, masque, metrique, valide = val_ds[k]
i, debut, fin = val_ds.index[k]
piece = val_ds.pieces[i]
zone = (masque & valide).numpy()
barres = np.flatnonzero(metrique[0].numpy())

for cle, m in modeles.items():
    with torch.no_grad():
        p = torch.sigmoid(m(x[None], masque[None], metrique[None], valide[None]))[0, 0][:, zone]
    print(f"{cle:20s} : attaques attendues {p.sum():.1f} (vraies {int(x[0][:, zone].sum())}) | "
          f"cases à p > 0,5 : {int((p > 0.5).sum())}")

variantes = sample_variants(modeles["avec transposition"], x, masque, metrique, valide, n_variantes=4, graine=0,
                            colonne="independante")       # tirage de l'étape 6 (résultats notés)
for n, v in enumerate(variantes):
    print(f"variante {n + 1} : {int(v[0][:, zone].sum())} attaques | communes avec l'original "
          f"{shared_attacks(v, x, zone):.2f}")
plot_variants(x, variantes, masque, valide, barres, S,
              path=DOSSIER / "variantes.png")
plt.show()

# un seul MIDI : l'original puis les 4 variantes, 2 mesures vides entre deux
variants_to_midi(x, variantes, piece, debut, fin, S, DOSSIER / "variantes_bout_a_bout.mid")
print("écrits dans", DOSSIER)

# %%
