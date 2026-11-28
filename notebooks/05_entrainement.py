# %% Démarrage : configs, historique de la run, fenêtres de validation (masques fixes)
import json

import matplotlib.pyplot as plt
import numpy as np
import torch

from infilling.data import ROOT, output_dir
from infilling.model import build_model, load_model_config
from infilling.representation import PITCH_MAX, PITCH_MIN
from infilling.train import load_config, load_corpus, make_loaders, reference_losses, run_name

S = load_config("representation.json")["cases_par_temps"]
F = load_config("fenetres.json")
M = load_model_config()
E = load_config("entrainement.json")
NOM = run_name(M, E)                                   # "gru_l256_c2_s0"
SORTIES = output_dir(NOM)                              # data/sorties/<nom du modèle>/

hist = json.loads((ROOT / "results" / "entrainement" / f"{NOM}.json").read_text())["historique"]
pieces = load_corpus(S, F)
_, val_loader = make_loaders(pieces, S, F, E)          # mêmes masques de validation que la run
val_ds = val_loader.dataset
ref = reference_losses(val_loader)
print(f"run {NOM} : {len(hist)} époques lues | fenêtres de validation : {len(val_ds)}")
print(f"repères (densité seule) : attaques {ref['perte_attaques']:.4f}, tenue {ref['perte_tenue']:.4f}, "
      f"total {ref['perte_attaques'] + ref['perte_tenue']:.4f}")

# %% Courbes d'apprentissage
ep = [h["epoque"] for h in hist]
fig, ax = plt.subplots(2, 2, figsize=(12, 7))

ax[0, 0].plot(ep, [h["perte_train"] for h in hist], "o-", label="train (moyenne de l'époque)")
ax[0, 0].plot(ep, [h["perte"] for h in hist], "o-", label="validation")
ax[0, 0].axhline(ref["perte_attaques"] + ref["perte_tenue"], color="grey", ls="--",
                 label="repère : densité seule")
ax[0, 0].set_title("perte totale (attaques + tenue)")

ax[0, 1].plot(ep, [h["perte_attaques"] for h in hist], "o-", color="tab:red", label="attaques")
ax[0, 1].axhline(ref["perte_attaques"], color="tab:red", ls="--", label="repère attaques")
ax[0, 1].plot(ep, [h["perte_tenue"] for h in hist], "o-", color="tab:blue", label="tenue")
ax[0, 1].axhline(ref["perte_tenue"], color="tab:blue", ls="--", label="repère tenue")
ax[0, 1].set_title("perte de validation par calque")

ax[1, 0].plot(ep, [h["f1_meilleur"] for h in hist], "o-", label="F1 au meilleur seuil")
ax[1, 0].plot(ep, [h["precision_meilleur"] for h in hist], ".--", label="précision (meilleur seuil)")
ax[1, 0].plot(ep, [h["rappel_meilleur"] for h in hist], ".--", label="rappel (meilleur seuil)")
ax[1, 0].plot(ep, [h["f1_05"] for h in hist], "o-", label="F1 au seuil 0,5")
ax[1, 0].set_title("attaques retrouvées (validation)")

ax[1, 1].plot(ep, [h["densite"] for h in hist], "o-", color="tab:green")
ax[1, 1].axhline(1.0, color="grey", ls="--")
ax[1, 1].set_title("densité prédite / densité vraie (1 = probabilités justes)")

for a in ax.flat:
    a.set_xlabel("époque")
    a.grid(alpha=0.3)
    if a.get_legend_handles_labels()[0]:
        a.legend(fontsize=8)
fig.tight_layout()
fig.savefig(SORTIES / "courbes.png", dpi=120)

best = min(hist, key=lambda h: h["perte"])
print(f"meilleure époque : {best['epoque']} | val {best['perte']:.4f} | F1 {best['f1_meilleur']:.3f} "
      f"(seuil {best['meilleur_seuil']:.2f}, précision {best['precision_meilleur']:.3f}, "
      f"rappel {best['rappel_meilleur']:.3f}) | densité {best['densite']:.2f}")

# %% Le meilleur modèle, rechargé sur le CPU (une run peut tourner en même temps sur mps)
ck = torch.load(ROOT / "checkpoints" / f"{NOM}.pt", map_location="cpu")
model = build_model(ck["config_modele"])
model.load_state_dict(ck["modele"])
model.eval()
print("modèle de l'époque", ck["epoque"], "| perte de validation", round(ck["validation"]["perte"], 4))

# %% Une fenêtre de validation : l'original, puis les probabilités du réseau dans la zone cachée
k = 120                                                # numéro de fenêtre : le changer pour en voir d'autres
x, masque, metrique, valide = val_ds[k]
with torch.no_grad():
    proba = torch.sigmoid(model(x[None], masque[None], metrique[None], valide[None]))[0].numpy()

i, debut, fin = val_ds.index[k]
row = val_ds.pieces[i]["row"]
x, masque, valide = x.numpy(), masque.numpy(), valide.numpy()
barres = np.flatnonzero(metrique[0].numpy())
zone = masque & valide
n = int(valide.sum())
etendue = [0, n / S, PITCH_MIN - 0.5, PITCH_MAX + 0.5]
lignes, colonnes = np.nonzero(x[0][:, :n] * zone[:n])  # vraies attaques de la zone cachée

fig, ax = plt.subplots(3, 1, figsize=(12, 11), sharex=True)
im = ax[0].imshow((x[1] + x[0])[:, :n], origin="lower", aspect="auto", cmap="Greys",
                  interpolation="nearest", extent=etendue)
fig.colorbar(im, ax=ax[0], pad=0.01)                  # même largeur que les deux images du dessous
for c in np.flatnonzero(zone):
    ax[0].axvspan(c / S, (c + 1) / S, color="tab:red", alpha=0.15, lw=0)
ax[0].set_title(f"{row['composer']} {row['title']} | colonnes {debut}-{fin} | original "
                "(noir = attaque, gris = tenue, rouge = zone cachée)", fontsize=9)

for a, calque, nom in ((ax[1], 0, "attaque"), (ax[2], 1, "tenue")):
    image = np.where(zone, proba[calque], 0.0)[:, :n]
    haut = max(0.05, float(image.max()))
    im = a.imshow(image, origin="lower", aspect="auto", cmap="magma_r", vmin=0, vmax=haut,
                  interpolation="nearest", extent=etendue)
    fig.colorbar(im, ax=a, pad=0.01)
    a.set_title(f"probabilité de {nom} dans la zone cachée (échelle de 0 à {haut:.2f})", fontsize=9)
ax[1].scatter((colonnes + 0.5) / S, lignes + PITCH_MIN, s=18, facecolors="none",
              edgecolors="tab:cyan", label="vraies attaques")
ax[1].legend(fontsize=8, loc="upper right")
for a in ax:
    for c in barres:
        a.axvline(c / S, color="tab:blue", lw=0.8)
    a.set_ylabel("hauteur MIDI")
ax[2].set_xlabel("temps")
fig.tight_layout()
fig.savefig(output_dir(NOM, f"fenetre_{k:03d}") / "prediction.png", dpi=120)

print(f"colonnes cachées : {int(zone.sum())} | vraies attaques : {len(lignes)} | "
      f"attaques attendues par le réseau (somme des probabilités) : {proba[0][:, zone].sum():.1f}")