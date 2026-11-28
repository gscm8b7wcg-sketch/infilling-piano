# %% Démarrage : GRU (avec transposition) contre transformer, mêmes fenêtres de validation
import json

import matplotlib.pyplot as plt
import numpy as np
import torch

from infilling.data import ROOT, output_dir
from infilling.evaluate import variant_measures
from infilling.model import build_model, count_parameters, load_model_config
from infilling.sampling import plot_variants, sample_variants, shared_attacks, variants_to_midi
from infilling.train import context_losses, context_windows, load_config, load_corpus, make_loaders, run_name

S = load_config("representation.json")["cases_par_temps"]
F = load_config("fenetres.json")
E = load_config("entrainement.json")
NOMS = {"GRU": run_name(load_model_config("modele.json"), E),                          # gru_l256_c2_s0_t6
        "transformer": run_name(load_model_config("modele_transformer.json"), E)}       # transformer_l192_c4_s0_t6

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
    print(f"{cle:12s} : {nom} | {count_parameters(modeles[cle]):,} réglages | {len(hist[cle])} époques | "
          f"meilleur modèle : époque {ck['epoque']}")

# %% Courbes : perte, F1 des attaques, densité, époque par époque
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
fig.savefig(output_dir(NOMS["transformer"]) / f"comparaison_{NOMS['GRU']}.png", dpi=120)
plt.show()

for cle, h in hist.items():
    b = min(h, key=lambda e: e["perte"])
    print(f"{cle:12s} : époque {b['epoque']:2d} | validation {b['perte']:.4f} (attaques {b['perte_attaques']:.4f}, "
          f"tenue {b['perte_tenue']:.4f}) | F1 {b['f1_meilleur']:.3f} (seuil {b['meilleur_seuil']:.2f}) | "
          f"densité {b['densite']:.2f}")

# %% Usage du contexte : perte des attaques dans la zone quand on cache en plus le préfixe, le suffixe, les deux
ks = context_windows(val_ds)
print(f"fenêtres de validation à zone d'un bloc avec du contexte des deux côtés : {len(ks)}")
print(f"{'':12s} {'tout':>8s} {'préfixe':>8s} {'suffixe':>8s} {'les deux':>9s} {'apport du contexte':>20s}")
for cle, m in modeles.items():
    r = context_losses(m, val_ds, ks, torch.device("cpu"))
    apport = (r["les_deux"] - r["tout"]) / r["les_deux"]
    print(f"{cle:12s} {r['tout']:8.4f} {r['prefixe']:8.4f} {r['suffixe']:8.4f} {r['les_deux']:9.4f} "
          f"{100 * apport:19.1f} %")

# %% Mesures musicales sur 150 fenêtres, 4 variantes par modèle (≈ 5 min)
# rythme : ressemblance de la mesure cachée avec la mesure visible la plus proche (plus haut = plus de répétition)
# hors contexte / frottement / demi-ton voisin : part des attaques concernées (plus bas = mieux)
choix = np.random.default_rng(0).choice(ks, 150, replace=False)
mesures = variant_measures(modeles, val_ds, choix,              # tirage de l'étape 6 (résultats notés)
                           reglages={cle: {"colonne": "independante"} for cle in modeles})
print(f"{'':12s} {'rythme':>8s} {'hors contexte':>14s} {'frottement':>11s} {'demi-ton voisin':>16s}")
for cle, d in mesures.items():
    print(f"{cle:12s} {d['rythme']:8.2f} {d['hors contexte']:14.3f} {d['frottement']:11.3f} {d['demi-ton voisin']:16.3f}")

# %% Écoute : fenêtres 25, 31, 36 ; image et MIDI bout à bout (original puis 4 variantes) pour chaque modèle
for k in (25, 31, 36):
    x, masque, metrique, valide = val_ds[k]
    i, debut, fin = val_ds.index[k]
    piece = val_ds.pieces[i]
    zone = (masque & valide).numpy()
    barres = np.flatnonzero(metrique[0].numpy())
    print(f"fenêtre {k} : {piece['row']['composer']} {piece['row']['title']} | "
          f"mesure(s) touchée(s) par la zone {[n + 1 for n, (a, b) in enumerate(zip(barres, [*barres[1:], len(zone)])) if zone[a:b].any()]} "
          f"| colonnes cachées {np.flatnonzero(zone)[[0, -1]].tolist()}")
    for cle, m in modeles.items():
        dossier = output_dir(NOMS[cle], f"fenetre_{k:03d}")
        variantes = sample_variants(m, x, masque, metrique, valide, n_variantes=4, graine=0,
                                    colonne="independante")
        print(f"  {cle:12s} : attaques {[int(v[0][:, zone].sum()) for v in variantes]} "
              f"(vraies {int(x[0][:, zone].sum())}) | communes avec l'original "
              f"{[round(shared_attacks(v, x, zone), 2) for v in variantes]}")
        plot_variants(x, variantes, masque, valide, barres, S, path=dossier / "variantes.png")
        plt.close()
        variants_to_midi(x, variantes, piece, debut, fin, S, dossier / "variantes_bout_a_bout.mid")
print("images et MIDI dans data/sorties/<modèle>/fenetre_<k>/")
