import argparse
import time

import torch

from infilling.model import build_model, choose_device, count_parameters, load_model_config
from infilling.train import (fit, grid_densities, init_output_bias, load_config, load_corpus,
                             make_loaders, reference_losses, run_name)

parser = argparse.ArgumentParser()
parser.add_argument("--modele", default="modele.json", help="config du réseau dans configs/")
parser.add_argument("--essai", action="store_true", help="une seule époque, fichiers suffixés _essai")
args = parser.parse_args()

S = load_config("representation.json")["cases_par_temps"]
F = load_config("fenetres.json")
M = load_model_config(args.modele)
E = load_config("entrainement.json")
device = choose_device()
nom = run_name(M, E, "_essai" if args.essai else "")
print("torch", torch.__version__, "| appareil", device, "| run", nom)
print("réseau :", M)
print("entraînement :", E)

t0 = time.perf_counter()
pieces = load_corpus(S, F)
train_loader, val_loader = make_loaders(pieces, S, F, E)
print(f"corpus chargé en {time.perf_counter() - t0:.0f} s | fenêtres : "
      f"train {len(train_loader.dataset)} ({len(train_loader)} lots), "
      f"validation {len(val_loader.dataset)} ({len(val_loader)} lots)")

ref = reference_losses(val_loader)
print(f"zones cachées de la validation : {100 * ref['densite_attaques']:.2f} % de cases avec attaque, "
      f"{100 * ref['densite_tenue']:.2f} % tenues")
print(f"repère (réseau qui ne connaît que la densité) : attaques {ref['perte_attaques']:.4f}, "
      f"tenue {ref['perte_tenue']:.4f}, total {ref['perte_attaques'] + ref['perte_tenue']:.4f}")

torch.manual_seed(M["graine"])
model = build_model(M)
densites = grid_densities([p for p in pieces if p["split"] == "train"])
init_output_bias(model, densites)
model = model.to(device)
print(f"réglages : {count_parameters(model)} | biais de sortie réglés sur les densités du train : "
      f"attaques {100 * densites[0]:.2f} %, tenue {100 * densites[1]:.2f} %")

fit(model, train_loader, val_loader, M, E, device, nom, max_epoques=1 if args.essai else None)
print(f"fini en {(time.perf_counter() - t0) / 60:.1f} min")