import argparse
import json
import time

import torch
from torch.utils.data import DataLoader

from infilling.data import ROOT
from infilling.evaluate import TEST_MESURES, test_dataset, test_evaluation, test_windows
from infilling.model import build_model, choose_device
from infilling.train import evaluate, load_config, load_corpus, reference_losses

parser = argparse.ArgumentParser()
parser.add_argument("--run", default="transformer_l192_c4_s0_t6_a", help="nom du modèle dans checkpoints/")
parser.add_argument("--par-piece", type=int, default=8, help="fenêtres par pièce de test")
parser.add_argument("--essai", action="store_true", help="3 pièces, 2 fenêtres, fichier suffixé _essai")
args = parser.parse_args()

S = load_config("representation.json")["cases_par_temps"]
F = load_config("fenetres.json")
E = load_config("entrainement.json")
t0 = time.perf_counter()
ck = torch.load(ROOT / "checkpoints" / f"{args.run}.pt", map_location="cpu")
model = build_model(ck["config_modele"])
model.load_state_dict(ck["modele"])
model.eval()
ds = test_dataset(load_corpus(S, F), S, F, E)
print(f"modèle {args.run} (époque {ck['epoque']}) | test : {len(ds.pieces)} pièces, {len(ds)} fenêtres")

# 1. Probabilités sur toutes les fenêtres de test (comme la validation pendant l'entraînement)
device = choose_device()
loader = DataLoader(ds, batch_size=E["taille_lot"], shuffle=False)
ref = reference_losses(loader)
proba = evaluate(model.to(device), loader, device)
model.cpu()
validation = min(json.loads((ROOT / "results" / "entrainement" / f"{args.run}.json").read_text())["historique"],
                 key=lambda e: e["perte"])
print(f"perte test {proba['perte']:.4f} (validation {validation['perte']:.4f}, repère densité seule "
      f"{ref['perte_attaques'] + ref['perte_tenue']:.4f}) | F1 {proba['f1_meilleur']:.3f} "
      f"(validation {validation['f1_meilleur']:.3f}) | densité {proba['densite']:.2f}")

# 2. Variantes : quatre méthodes, chaque pièce comptée une fois
fenetres = test_windows(ds, 2 if args.essai else args.par_piece)
if args.essai:
    fenetres = dict(list(fenetres.items())[:3])
print(f"variantes : {len(fenetres)} pièces, {sum(len(k) for k in fenetres.values())} fenêtres")
par_piece, toutes, par_compositeur = test_evaluation(
    model, ds, fenetres,
    progression=lambda n, N, c, t: print(f"  {n:2d}/{N} {c} / {t} ({(time.perf_counter() - t0) / 60:.1f} min)"))

print(f"\n{'':32s}" + "".join(f"{m:>18s}" for m in TEST_MESURES))
for c, d in toutes.items():
    print(f"{c:32s}" + "".join(f"{d[m][0]:10.3f} ± {d[m][1]:5.3f}" for m in TEST_MESURES))

nom = f"test_{args.run}" + ("_essai" if args.essai else "")
sortie = ROOT / "results" / "evaluation" / f"{nom}.json"
sortie.parent.mkdir(parents=True, exist_ok=True)
sortie.write_text(json.dumps({
    "modele": args.run, "epoque": ck["epoque"],
    "fenetres": {"pieces": len(fenetres), "par_piece": args.par_piece,
                 "total": sum(len(k) for k in fenetres.values())},
    "probabilites": {"test": proba, "repere_densite_seule": ref, "validation": validation},
    "toutes_pieces": toutes, "par_compositeur": par_compositeur, "par_piece": par_piece,
}, indent=1, ensure_ascii=False))
print(f"\nécrit : {sortie.relative_to(ROOT)} | {(time.perf_counter() - t0) / 60:.1f} min")
