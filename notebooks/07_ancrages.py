# %% Démarrage : le transformer de l'étape 5c et le transformer qui lit un calque d'ancrages (étape 7)
import json

import matplotlib.pyplot as plt
import numpy as np
import torch

from infilling.data import ROOT, output_dir
from infilling.evaluate import anchor_losses, anchors_from_original, variant_measures
from infilling.model import build_model, load_model_config
from infilling.sampling import anchor_cells, plot_variants, sample_variants, shared_attacks, variants_to_midi
from infilling.train import context_windows, load_config, load_corpus, make_loaders, run_name

S = load_config("representation.json")["cases_par_temps"]
F = load_config("fenetres.json")
E = load_config("entrainement.json")
NOMS = {"sans calque": run_name(load_model_config("modele_transformer.json"), E),           # ..._t6
        "avec calque": run_name(load_model_config("modele_transformer_ancrages.json"), E)}  # ..._t6_a
NOTES = ["do", "do#", "ré", "ré#", "mi", "fa", "fa#", "sol", "sol#", "la", "la#", "si"]

pieces = load_corpus(S, F)
_, val_loader = make_loaders(pieces, S, F, E)
val_ds = val_loader.dataset
modeles = {}
for cle, nom in NOMS.items():
    ck = torch.load(ROOT / "checkpoints" / f"{nom}.pt", map_location="cpu")
    modeles[cle] = build_model(ck["config_modele"])
    modeles[cle].load_state_dict(ck["modele"])
    modeles[cle].eval()
    b = min(json.loads((ROOT / "results" / "entrainement" / f"{nom}.json").read_text())["historique"],
            key=lambda e: e["perte"])
    print(f"{cle:12s} : {nom} | meilleur modèle : époque {ck['epoque']} | validation sans ancrage "
          f"{b['perte']:.4f} | F1 {b['f1_meilleur']:.3f} | densité {b['densite']:.2f}")
ks = context_windows(val_ds)
print(f"fenêtres à contexte des deux côtés : {len(ks)}")


def lisible(ancrage, barres):
    """(hauteur MIDI, colonne, durée) -> « sol4, mesure 2, temps 2 + 6/12, 12 cases »."""
    h, c, d = ancrage
    m = int(np.searchsorted(barres, c, side="right")) - 1
    temps, case = divmod(c - barres[m], S)
    return f"{NOTES[h % 12]}{h // 12 - 1}, mesure {m + 1}, temps {temps + 1}" + \
           (f" + {case}/{S}" if case else "") + f", {d} cases"


# %% Le réseau se sert-il des ancrages ? Perte des attaques hors ancrages, sans puis avec ancrages (150 fenêtres)
choix = np.random.default_rng(0).choice(ks, 150, replace=False)
print(f"{'':12s} {'ancrages / mesure':>18s} {'sans':>8s} {'avec':>8s} {'gain':>7s}")
for cle, m in modeles.items():
    for n in (1, 2, 4):
        r = anchor_losses(m, val_ds, choix, n)
        print(f"{cle:12s} {n:18d} {r['sans']:8.4f} {r['avec']:8.4f} {100 * (1 - r['avec'] / r['sans']):6.1f} %")

# %% Fenêtre 31 : deux vraies notes imposées dans la mesure cachée ; variantes des deux réseaux
k = 31
x, masque, metrique, valide = val_ds[k]
i, debut, fin = val_ds.index[k]
piece = val_ds.pieces[i]
zone = (masque & valide).numpy()
barres = np.flatnonzero(metrique[0].numpy())
ancrages = anchors_from_original(x, zone, barres, 2, np.random.default_rng(0))
print("ancrages :", *[lisible(a, barres) for a in ancrages], sep="\n  ")
force_att = anchor_cells(ancrages, zone)[0]

for cle, m in modeles.items():
    dossier = output_dir(NOMS[cle], f"fenetre_{k:03d}")
    avec = sample_variants(m, x, masque, metrique, valide, n_variantes=4, graine=0, ancrages=ancrages)
    print(f"{cle:12s} : attaques {[int(v[0][:, zone].sum()) for v in avec]} (vraies {int(x[0][:, zone].sum())}) | "
          f"communes avec l'original, ancrages non comptés "
          f"{[round(shared_attacks(v, x, zone, force_att), 2) for v in avec]}")
    plot_variants(x, avec, masque, valide, barres, S, ancrages=ancrages,
                  titres=["original"] + [f"{cle} : variante {n + 1} avec ancrages" for n in range(4)],
                  path=dossier / "variantes_ancrages.png")
    plt.show()
    variants_to_midi(x, avec, piece, debut, fin, S, dossier / "variantes_ancrages_bout_a_bout.mid")
print("images et MIDI : data/sorties/<modèle>/fenetre_031/variantes_ancrages*")

# %% Le reste s'adapte-t-il ? 0, 1, 2, 4 vraies notes imposées par mesure, 150 fenêtres, deux réseaux (≈ 13 min)
# communes : attaques communes avec l'original, ancrages non comptés (plus haut = le modèle suit l'original)
# respect : part des ancrages présents dans les variantes (doit valoir 1)
colonnes = ["communes", "respect", "attaques", "rythme", "hors contexte", "frottement", "accords entre"]
print(f"{'':26s}" + "".join(f"{c:>14s}" for c in colonnes))
for n in (0, 1, 2, 4):
    r = variant_measures(modeles, val_ds, choix, ancrages_par_mesure=n)
    if n == 0:
        print(f"{'original':26s}" + "".join(f"{r['original'][c]:14.3f}" for c in colonnes))
    for cle in modeles:
        print(f"{f'{cle}, {n} ancrage(s)':26s}" + "".join(f"{r[cle][c]:14.3f}" for c in colonnes))

# %% Et si le compositeur fournit des temps entiers ? Erreur sur un temps cible quand 0, 1, 3... autres temps
# de la zone sont donnés (zones de 1 ou 2 mesures à 4 temps, toutes les fenêtres à contexte des deux côtés)
from infilling.evaluate import revealed_beats

S = load_config("representation.json")["cases_par_temps"]
r = revealed_beats(modeles["avec calque"], val_ds, ks, S)
for (nm, n), d in r.items():
    base = r[(nm, 0)]["perte"]
    print(f"zone de {nm} mesure(s), {n} temps fournis sur {4 * nm} : erreur {d['perte']:.4f} "
          f"(baisse {100 * (1 - d['perte'] / base):4.1f} %) | chance médiane des vraies notes {100 * d['mediane']:4.1f} % "
          f"| sûres (> 50 %) {100 * d['sures']:4.1f} % | {d['notes']} notes")

