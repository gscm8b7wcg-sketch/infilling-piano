"""Compare cpu et mps sur le réseau de l'étape 4 : mêmes calculs ? quelle vitesse ?

1. Passe avant : mêmes logits ? (mode évaluation, sans dropout)
2. Passe arrière : mêmes gradients ? (dropout coupé)
3. Vingt pas d'Adam : mêmes pertes, mêmes réglages à l'arrivée ?
4. Vitesse : temps d'un lot de 64 (avant + arrière) et d'une époque.

Lancement, depuis la racine du dépôt : python scripts/bench_device.py
Exige PyTorch 2.14.x sur macOS 14 (avec 2.15, mps fait planter le processus).
"""
import copy
import time

import torch
import torch.nn.functional as Fn

from infilling.model import InfillGRU, count_parameters

AUTRE = "mps"          # l'appareil comparé au cpu
SEUIL_GRAD = 1e-4      # écart relatif toléré sur les gradients
SEUIL_PERTE = 1e-3     # écart relatif toléré sur les pertes après 20 pas


def lot_invente(B=64, L=192, graine=0):
    g = torch.Generator().manual_seed(graine)
    x = (torch.rand(B, 2, 88, L, generator=g) < 0.02).to(torch.uint8)
    masque = torch.zeros(B, L, dtype=torch.bool)
    masque[:, 48:96] = True
    valide = torch.zeros(B, L, dtype=torch.bool)
    valide[:, :144] = True
    metrique = torch.zeros(B, 2, L, dtype=torch.uint8)
    metrique[:, 0, 0:144:48] = 1
    metrique[:, 1, 0:144:12] = 1
    return x, masque, metrique, valide


def vers(lot, device):
    return [t.to(device) for t in lot]


def perte_essai(model, lot):
    """Perte d'essai : entropie croisée moyenne sur les cases des colonnes cachées et valides."""
    x, masque, metrique, valide = lot
    logits = model(x, masque, metrique, valide)                    # [B, 2, 88, L]
    zone = (masque & valide)[:, None, None, :].expand_as(logits)   # même forme que logits
    return Fn.binary_cross_entropy_with_logits(logits[zone], x.float()[zone])


def deux_modeles(dropout):
    """Le même réseau (mêmes réglages de départ) sur le cpu et sur l'autre appareil."""
    torch.manual_seed(0)
    model_cpu = InfillGRU(dropout=dropout)
    model_autre = copy.deepcopy(model_cpu).to(AUTRE)
    return model_cpu, model_autre


def synchro(device):
    if torch.device(device).type == "mps":
        torch.mps.synchronize()


def compare_sorties(lot):
    model_cpu, model_autre = deux_modeles(dropout=0.1)
    model_cpu.eval()
    model_autre.eval()
    with torch.no_grad():
        sortie_cpu = model_cpu(*lot)
        sortie_autre = model_autre(*vers(lot, AUTRE)).cpu()
    ecart = (sortie_cpu - sortie_autre).abs().max().item()
    print(f"écart max des logits : {ecart:.2e}   (attendu < 1e-3)")


def compare_gradients(lot):
    model_cpu, model_autre = deux_modeles(dropout=0.0)
    model_cpu.train()
    model_autre.train()
    perte_cpu = perte_essai(model_cpu, lot)
    perte_autre = perte_essai(model_autre, vers(lot, AUTRE))
    perte_cpu.backward()
    perte_autre.backward()
    print(f"perte : cpu {perte_cpu.item():.6f} | {AUTRE} {perte_autre.item():.6f}")

    ecarts = []
    for (nom, p_cpu), p_autre in zip(model_cpu.named_parameters(), model_autre.parameters()):
        g_cpu = p_cpu.grad
        g_autre = p_autre.grad.cpu()
        relatif = ((g_cpu - g_autre).norm() / g_cpu.norm()).item()
        ecarts.append((relatif, nom, tuple(g_cpu.shape)))
    ecarts.sort(reverse=True)
    print("les 3 groupes de réglages les plus éloignés (écart relatif des gradients) :")
    for relatif, nom, forme in ecarts[:3]:
        print(f"  {nom:28s} {str(forme):14s} {relatif:.2e}")
    pire = ecarts[0][0]
    print(f"pire écart relatif : {pire:.2e}   ->", "OK" if pire < SEUIL_GRAD else "TROP GRAND")


def compare_adam(n_pas=20):
    model_cpu, model_autre = deux_modeles(dropout=0.0)
    model_cpu.train()
    model_autre.train()
    opt_cpu = torch.optim.Adam(model_cpu.parameters(), lr=1e-3)
    opt_autre = torch.optim.Adam(model_autre.parameters(), lr=1e-3)
    pertes_cpu, pertes_autre = [], []
    for pas in range(n_pas):
        lot = lot_invente(graine=pas)                 # un lot différent à chaque pas
        for model, opt, pertes, device in (
            (model_cpu, opt_cpu, pertes_cpu, "cpu"),
            (model_autre, opt_autre, pertes_autre, AUTRE),
        ):
            opt.zero_grad()
            perte = perte_essai(model, vers(lot, device))
            perte.backward()
            opt.step()
            pertes.append(perte.item())

    print(f"{'pas':>4} | {'cpu':>9} | {AUTRE:>9} | écart relatif")
    for pas in (0, 4, 9, 14, n_pas - 1):
        a, b = pertes_cpu[pas], pertes_autre[pas]
        print(f"{pas:>4} | {a:9.6f} | {b:9.6f} | {abs(a - b) / a:.2e}")
    pire = max(abs(a - b) / a for a, b in zip(pertes_cpu, pertes_autre))
    ecart_reglages = max(
        (p.detach() - q.detach().cpu()).abs().max().item()
        for p, q in zip(model_cpu.parameters(), model_autre.parameters())
    )
    print(f"pire écart relatif des pertes : {pire:.2e}   ->", "OK" if pire < SEUIL_PERTE else "TROP GRAND")
    print(f"écart max des réglages après {n_pas} pas : {ecart_reglages:.2e}")


def temps_pas(model, lot, device, n=3):
    """Temps moyen d'un passage avant + arrière sur le lot (après un tour de chauffe)."""
    model.train()
    lot = vers(lot, device)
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


def compare_vitesse(lot):
    model_cpu, model_autre = deux_modeles(dropout=0.1)
    t_cpu = temps_pas(model_cpu, lot, "cpu")
    t_autre = temps_pas(model_autre, lot, AUTRE)
    print(f"lot de 64 : cpu {t_cpu:.3f} s | {AUTRE} {t_autre:.3f} s | {AUTRE} {t_cpu / t_autre:.1f} fois plus rapide")
    print(f"une époque (388 lots) : cpu {388 * t_cpu / 60:.1f} min | {AUTRE} {388 * t_autre / 60:.1f} min")


if __name__ == "__main__":
    print("torch", torch.__version__, "| réglages :", count_parameters(InfillGRU()))
    lot = lot_invente()
    print("\n1. Passe avant (mode évaluation)")
    compare_sorties(lot)
    print("\n2. Passe arrière (dropout coupé)")
    compare_gradients(lot)
    print("\n3. Vingt pas d'Adam (dropout coupé)")
    compare_adam()
    print("\n4. Vitesse")
    compare_vitesse(lot)
