# %% Démarrage : résultats de scripts/evaluate.py (39 pièces de test, jamais vues)
import json

import matplotlib.pyplot as plt
import numpy as np
import torch

from infilling.data import ROOT, output_dir
from infilling.evaluate import TEST_MESURES, test_dataset, test_methods, test_windows
from infilling.model import build_model
from infilling.sampling import plot_variants, variants_to_midi
from infilling.train import load_config, load_corpus

NOM = "transformer_l192_c4_s0_t6_a"
R = json.loads((ROOT / "results" / "evaluation" / f"test_{NOM}.json").read_text())
SORTIES = output_dir(NOM, "evaluation")
p, v, ref = R["probabilites"]["test"], R["probabilites"]["validation"], R["probabilites"]["repere_densite_seule"]
print(f"{NOM} (époque {R['epoque']}) | {R['fenetres']['pieces']} pièces, {R['fenetres']['total']} fenêtres pour les variantes")
print(f"perte    : test {p['perte']:.4f} | validation {v['perte']:.4f} | repère densité seule (test) "
      f"{ref['perte_attaques'] + ref['perte_tenue']:.4f}")
print(f"F1       : test {p['f1_meilleur']:.3f} | validation {v['f1_meilleur']:.3f}")
print(f"densité  : test {p['densite']:.2f} | validation {v['densite']:.2f}")

# %% Tableau : toutes pièces (moyenne ± 2 erreurs types sur les pièces), puis par compositeur
def tableau(d, titre):
    print(f"\n{titre}")
    print(f"{'':32s}" + "".join(f"{m:>18s}" for m in TEST_MESURES))
    for c, mesures in d.items():
        if c != "n_pieces":
            print(f"{c:32s}" + "".join(f"{mesures[m][0]:10.3f} ± {mesures[m][1]:5.3f}" for m in TEST_MESURES))


tableau(R["toutes_pieces"], f"toutes les pièces ({R['fenetres']['pieces']})")
for g, d in R["par_compositeur"].items():
    tableau(d, f"{g} ({d['n_pieces']} pièces)")

# %% Graphique : cinq mesures, quatre méthodes et l'original, barres = ± 2 erreurs types sur les pièces
mesures = ["communes", "diversité", "rythme", "frottement", "accords entre"]
methodes = list(R["toutes_pieces"])
fig, ax = plt.subplots(1, len(mesures), figsize=(18, 4))
for a, m in zip(ax, mesures):
    moy = [R["toutes_pieces"][c][m][0] for c in methodes]
    err = [R["toutes_pieces"][c][m][1] for c in methodes]
    a.bar(range(len(methodes)), np.nan_to_num(moy), yerr=np.nan_to_num(err), capsize=3,
          color=["grey", "tab:orange", "tab:red", "tab:blue", "tab:green"])
    a.set_xticks(range(len(methodes)), [c.replace(" de la voisine", "\nde la voisine").replace(", ", ",\n")
                                        for c in methodes], fontsize=7, rotation=45, ha="right")
    a.set_title(m)
    a.grid(alpha=0.3, axis="y")
fig.suptitle(f"Test : {R['fenetres']['pieces']} pièces jamais vues, chaque pièce comptée une fois")
fig.tight_layout()
fig.savefig(SORTIES / "evaluation_test.png", dpi=120)
plt.show()

# %% Une fenêtre de test (Bach) : l'original, puis une variante de chaque méthode (image et MIDI bout à bout)
S = load_config("representation.json")["cases_par_temps"]
F = load_config("fenetres.json")
E = load_config("entrainement.json")
ds = test_dataset(load_corpus(S, F), S, F, E)
ck = torch.load(ROOT / "checkpoints" / f"{NOM}.pt", map_location="cpu")
modele = build_model(ck["config_modele"])
modele.load_state_dict(ck["modele"])
modele.eval()

fenetres = test_windows(ds, R["fenetres"]["par_piece"])
i = next(i for i in fenetres if ds.pieces[i]["row"]["composer"] == "Bach")   # à changer pour une autre pièce
k = fenetres[i][0]
x, masque, metrique, valide = ds[k]
_, debut, fin = ds.index[k]
piece = ds.pieces[i]
print(f"{piece['row']['composer']} / {piece['row']['title']} | fenêtre {k}")
variantes, titres = [], []
for nom, f in test_methods(modele).items():
    variantes.append(f(x, masque, metrique, valide, k)[0])
    titres.append(nom)
dossier = output_dir(NOM, "evaluation", f"test_fenetre_{k:04d}")
plot_variants(x, variantes, masque, valide, np.flatnonzero(metrique[0].numpy()), S,
              titres=["original"] + titres, path=dossier / "methodes.png")
plt.show()
# un seul MIDI : original, recopie, hasard, modèle libre, modèle + rythme de la voisine
variants_to_midi(x, variantes, piece, debut, fin, S, dossier / "methodes_bout_a_bout.mid")
print("écrits dans", dossier)

# %% Figure du README : le compromis « variées » (différence entre variantes) contre « cohérentes » (rythme du contexte)
T = R["toutes_pieces"]
points = [("recopie de la voisine", "Recopie de la voisine", "#eb6834", (12, 8), "left", "bottom"),
          ("notes au hasard", "Notes au hasard", "#eb6834", (-12, 10), "right", "bottom"),
          ("modèle, libre", "Modèle, libre", "#2a78d6", (-12, -8), "right", "top"),
          ("modèle + rythme de la voisine", "Modèle + rythme de la voisine", "#2a78d6", (-12, 8), "right", "bottom")]
fig, ax = plt.subplots(figsize=(7.5, 5.2))
fig.patch.set_facecolor("#fcfcfb")
ax.set_facecolor("#fcfcfb")
ax.axhline(T["original"]["rythme"][0], color="#52514e", lw=1, ls="--", zorder=1)
ax.text(0.3, T["original"]["rythme"][0] - 0.012, "rythme de l'original", color="#52514e", fontsize=9, ha="center", va="top")
for cle, nom, couleur, decalage, ha, va in points:
    x_, y_ = np.nan_to_num(T[cle]["diversité"][0]), T[cle]["rythme"][0]
    ax.scatter(x_, y_, s=110, color=couleur, edgecolor="#fcfcfb", linewidth=2, zorder=3)
    frott = round(100 * T[cle]["frottement"][0])
    ax.annotate(f"{nom}\n{frott} frottements sur 100", (x_, y_), xytext=decalage, textcoords="offset points",
                ha=ha, va=va, fontsize=9, color="#0b0b0b")
ax.scatter([], [], s=80, color="#eb6834", label="méthodes naïves")
ax.scatter([], [], s=80, color="#2a78d6", label="notre modèle")
ax.legend(loc="lower left", frameon=False, fontsize=9)
ax.set_xlim(-0.05, 1.05)
ax.set_ylim(0.3, 1.15)
ax.set_yticks(np.arange(0.3, 1.01, 0.1))
ax.set_xlabel("différence entre les variantes d'une même zone  →  plus variées", color="#52514e")
ax.set_ylabel("ressemblance avec le rythme du contexte  →  plus cohérentes", color="#52514e")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color("#c3c2b7")
ax.tick_params(colors="#52514e")
ax.grid(alpha=0.25)
ax.set_title(f"{R['fenetres']['pieces']} pièces jamais vues : seul le modèle est à la fois varié et cohérent",
             fontsize=11, color="#0b0b0b", loc="left")
fig.tight_layout()
fig.savefig(SORTIES / "compromis_test.png", dpi=150, facecolor="#fcfcfb")
fig.savefig(ROOT / "rapport" / "figures" / "compromis_test.png", dpi=150, facecolor="#fcfcfb")
plt.show()
