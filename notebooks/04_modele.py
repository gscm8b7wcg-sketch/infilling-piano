# %% 

import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from infilling.data import ROOT, DATA_DIR, load_metadata
from infilling.asap import load_asap_metadata, asap_split, asap_piece_key
from infilling.masks import load_piece, list_windows, make_window, random_mask
from infilling.model import (load_model_config, build_model, prepare_input,
                             count_parameters, choose_device)

S = json.loads((ROOT / "configs" / "representation.json").read_text())["cases_par_temps"]
F = json.loads((ROOT / "configs" / "fenetres.json").read_text())
M = load_model_config()
L = F["max_temps"] * S                                       # 192

asap_rows = load_asap_metadata()
split = asap_split(asap_rows, load_metadata(DATA_DIR / "maestro-v3.0.0"))
partitions = {r["midi_score"]: r for r in asap_rows}

def dossier(r):
    return str(Path(r["midi_score"]).parent)

dossiers = {dossier(r) for r in partitions.values()}
garder = [r for r in partitions.values()
          if not (dossier(r).endswith("_no_repeat")
                  and dossier(r).removesuffix("_no_repeat") in dossiers)]

pieces = []
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for r in garder:
        p = load_piece(r, S)
        p["split"] = split[asap_piece_key(r)]
        p["fenetres"], p["ecartees"] = list_windows(p, S, F["n_mesures"], F["max_temps"])
        pieces.append(p)

print("partitions :", len(pieces), "| config du modèle :", M)

# %% Un lot de 8 fenêtres du train, avec leurs masques
rng = np.random.default_rng(F["graine"])
train = [p for p in pieces if p["split"] == "train" and p["fenetres"]]

lot = []
for _ in range(8):
    p = train[rng.integers(len(train))]
    debut, fin = p["fenetres"][rng.integers(len(p["fenetres"]))]
    x, metrique, valide, barres = make_window(p, debut, fin, S, F["max_temps"])
    masque = random_mask(barres, fin - debut, rng, F["p_masque_partiel"], L)   # fin - debut = colonnes réelles
    lot.append((x, metrique, valide, masque))

xb   = torch.from_numpy(np.stack([e[0] for e in lot]))     
metb = torch.from_numpy(np.stack([e[1] for e in lot]))    
valb = torch.from_numpy(np.stack([e[2] for e in lot]))     
masb = torch.from_numpy(np.stack([e[3] for e in lot]))     

print("x", tuple(xb.shape), xb.dtype, "| metrique", tuple(metb.shape),
      "| valide", tuple(valb.shape), valb.dtype, "| masque", tuple(masb.shape), masb.dtype)
print("colonnes valides par fenêtre :", valb.sum(1).tolist())
print("colonnes cachées par fenêtre :", masb.sum(1).tolist())
a_trouver = (xb[:, 0] * masb[:, None, :]).sum(dim=(1, 2))  # attaques dans les colonnes cachées
print("attaques à retrouver par fenêtre :", a_trouver.tolist())

# %% L'entrée du réseau : 180 valeurs par colonne
entree = prepare_input(xb, masb, metb, valb)
print("entrée :", tuple(entree.shape), entree.dtype)
print("somme des cases de grille dans les colonnes cachées (attendu 0) :",
      entree[masb.bool()][:, :176].sum().item())
print("somme des cases de grille dans les colonnes visibles :",
      entree[~masb.bool()][:, :176].sum().item())
f = 0
c = int(masb[f].nonzero()[0])                              # première colonne cachée de la fenêtre 0
print(f"fenêtre {f}, colonne cachée {c} : masque, metrique, valide =", entree[f, c, 176:].tolist())

# %% Le réseau : nombre de réglages, passage d'un lot
device = choose_device()
torch.manual_seed(M["graine"])
model = build_model(M).to(device)
print(model)
print("réglages :", f"{count_parameters(model):,}".replace(",", " "), "| appareil :", device)

model.eval()
with torch.no_grad():
    logits = model(xb.to(device), masb.to(device), metb.to(device), valb.to(device))
proba = torch.sigmoid(logits)
print("sortie :", tuple(logits.shape), logits.dtype)
print(f"logits : min {logits.min().item():.3f}, max {logits.max().item():.3f} | "
      f"probabilité moyenne {proba.mean().item():.3f}")

# %% Test de fuite : la sortie ne doit pas dépendre des cases cachées
model.eval()
g = torch.Generator().manual_seed(1)
bruit = (torch.rand(xb.shape, generator=g) < 0.5).to(xb.dtype)       # grille au hasard
cache = masb.bool()[:, None, None, :].expand_as(xb)                  # cases des colonnes cachées
vis = (~masb.bool() & valb.bool())[:, None, None, :].expand_as(xb)   # cases visibles et réelles

def sortie(x):
    with torch.no_grad():
        return model(x.to(device), masb.to(device), metb.to(device), valb.to(device))

ref = sortie(xb)
ecart_cache = (sortie(torch.where(cache, bruit, xb)) - ref).abs().max().item()
ecart_vis = (sortie(torch.where(vis, bruit, xb)) - ref).abs().max().item()
print(f"cases cachées remplacées par du hasard : écart max = {ecart_cache}   (attendu 0)")
print(f"cases visibles remplacées par du hasard : écart max = {ecart_vis:.4f} (attendu > 0)")

# %% Temps d'un pas d'entraînement sur un lot de 64 (pour prévoir l'étape 5)
model.train()
x64, m64, met64, v64 = (t.repeat(8, *[1] * (t.dim() - 1)).to(device) for t in (xb, masb, metb, valb))

def synchro():
    if device.type == "mps":
        torch.mps.synchronize()

for i in range(4):                                         # 1 tour de chauffe + 3 mesurés
    synchro()
    t0 = time.perf_counter()
    out = model(x64, m64, met64, v64)
    out.mean().backward()                                  # fausse perte : on mesure seulement le temps
    model.zero_grad()
    synchro()
    if i > 0:
        print(f"lot de 64 : {time.perf_counter() - t0:.3f} s")
print("lots par époque (24 801 fenêtres / 64) :", int(np.ceil(24801 / 64)))
# %%
