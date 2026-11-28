

# %% Démarrage
import json
from collections import Counter
from pathlib import Path
import numpy as np
from tqdm import tqdm
from infilling.data import ROOT, DATA_DIR, load_metadata, output_dir
from infilling.asap import load_asap_metadata, asap_split, asap_piece_key
from infilling.masks import load_piece, list_windows, make_window, random_mask, plot_window

S = json.loads((ROOT / "configs" / "representation.json").read_text())["cases_par_temps"]
F = json.loads((ROOT / "configs" / "fenetres.json").read_text())

asap_rows = load_asap_metadata()
split = asap_split(asap_rows, load_metadata(DATA_DIR / "maestro-v3.0.0"))
partitions = {r["midi_score"]: r for r in asap_rows}

def dossier(r):
    return str(Path(r["midi_score"]).parent)

dossiers = {dossier(r) for r in partitions.values()}
garder = [r for r in partitions.values()
          if not (dossier(r).endswith("_no_repeat")
                  and dossier(r).removesuffix("_no_repeat") in dossiers)]
print("partitions :", len(partitions), "->", len(garder), "après retrait des doublons _no_repeat")

# %% Toutes les partitions : fenêtres par split
pieces = []
for r in tqdm(garder):
    p = load_piece(r, S)
    p["split"] = split[asap_piece_key(r)]
    p["fenetres"], p["ecartees"] = list_windows(p, S, F["n_mesures"], F["max_temps"])
    pieces.append(p)

for nom in ["train", "validation", "test"]:
    ps = [p for p in pieces if p["split"] == nom]
    n_f = sum(len(p["fenetres"]) for p in ps)
    longues = sum(p["ecartees"]["trop_longues"] for p in ps)
    incert = sum(p["ecartees"]["incertaines"] for p in ps)
    print(f"{nom:>10}  partitions {len(ps):3}  fenêtres {n_f:6}  "
          f"écartées : trop longues {longues}, temps incertain {incert}")

longueurs = Counter((b - a) // S for p in pieces for a, b in p["fenetres"])
print("longueur des fenêtres (en temps) :", sorted(longueurs.items()))
print("sans fenêtre :", sum(len(p["fenetres"]) == 0 for p in pieces), "partitions")
print("plus grand nombre de fenêtres :",
      sorted(((len(p["fenetres"]), p["row"]["midi_score"]) for p in pieces), reverse=True)[:3])

# %% Trois fenêtres d'entraînement tirées au hasard, avec leur masque
rng = np.random.default_rng(F["graine"])
sorties = output_dir("donnees")
train = [p for p in pieces if p["split"] == "train" and p["fenetres"]]

for k in range(3):
    p = train[rng.integers(len(train))]
    a, b = p["fenetres"][rng.integers(len(p["fenetres"]))]
    x, metrique, valide, barres = make_window(p, a, b, S, F["max_temps"])
    masque = random_mask(barres, b - a, rng, F["p_masque_partiel"], len(valide))
    titre = f'{p["row"]["midi_score"]}  colonnes {a}-{b}'
    print(titre, x.shape, metrique.shape, "valides :", valide.sum(), " cachées :", masque.sum(),
          " barres :", barres)
    plot_window(x, masque, valide, barres, S, titre, path=sorties / f"fenetre_{k}.png")
# %%
