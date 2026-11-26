"""Compare cpu et mps sur le réseau de l'étape 4 : mêmes résultats ? quelle vitesse ?

Lancement, depuis la racine du dépôt : python scripts/bench_device.py
À lancer seulement si scripts/diag_mps.py ne plante plus (sinon mps fait tout planter).
"""
import copy
import time

import torch

from infilling.model import InfillGRU, count_parameters


def lot_invente(B=64, L=192):
    """Un lot de 64 fenêtres inventées, de la forme des vraies."""
    g = torch.Generator().manual_seed(0)
    x = (torch.rand(B, 2, 88, L, generator=g) < 0.02).to(torch.uint8)
    masque = torch.zeros(B, L, dtype=torch.bool)
    masque[:, 48:96] = True
    valide = torch.zeros(B, L, dtype=torch.bool)
    valide[:, :144] = True
    metrique = torch.zeros(B, 2, L, dtype=torch.uint8)
    metrique[:, 0, 0:144:48] = 1
    metrique[:, 1, 0:144:12] = 1
    return x, masque, metrique, valide


def synchro(device):
    if device.type == "mps":
        torch.mps.synchronize()


def temps_pas(model, lot, device, n=3):
    """Temps moyen d'un passage avant + arrière sur le lot (après un tour de chauffe)."""
    model.train()
    lot = [t.to(device) for t in lot]
    durees = []
    for i in range(n + 1):
        synchro(device)
        t0 = time.perf_counter()
        out = model(*lot)
        out.float().pow(2).mean().backward()          # fausse perte : on mesure seulement le temps
        model.zero_grad()
        synchro(device)
        if i > 0:
            durees.append(time.perf_counter() - t0)
    return sum(durees) / len(durees)


if __name__ == "__main__":
    print("torch", torch.__version__)
    torch.manual_seed(0)
    model_cpu = InfillGRU()
    model_mps = copy.deepcopy(model_cpu).to("mps")    # mêmes réglages sur les deux appareils
    print("réglages :", count_parameters(model_cpu))
    lot = lot_invente()

    # 1. Mêmes résultats ? (mode évaluation : pas de dropout)
    model_cpu.eval()
    model_mps.eval()
    with torch.no_grad():
        sortie_cpu = model_cpu(*lot)
        sortie_mps = model_mps(*[t.to("mps") for t in lot]).cpu()
    ecart = (sortie_cpu - sortie_mps).abs().max().item()
    print(f"écart max cpu / mps sur les logits : {ecart:.2e}   (attendu < 1e-3)")

    # 2. Quelle vitesse ? (lot de 64, passage avant + arrière)
    t_cpu = temps_pas(model_cpu, lot, torch.device("cpu"))
    t_mps = temps_pas(model_mps, lot, torch.device("mps"))
    print(f"lot de 64 : cpu {t_cpu:.3f} s | mps {t_mps:.3f} s | mps {t_cpu / t_mps:.1f} fois plus rapide")
    print(f"une époque (388 lots) : cpu {388 * t_cpu / 60:.1f} min | mps {388 * t_mps / 60:.1f} min")