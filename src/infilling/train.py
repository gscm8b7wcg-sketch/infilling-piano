"""Étape 5 : entraînement du modèle masqué."""

import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

from infilling.asap import asap_piece_key, asap_split, load_asap_metadata
from infilling.data import DATA_DIR, ROOT, load_metadata
from infilling.masks import list_windows, load_piece, make_window, random_mask
from infilling.representation import N_PITCHES

# Seuils essayés pour décider « attaque ou non » : 0,01 à 0,04, puis 0,05 à 0,95 par pas de 0,05
SEUILS = torch.cat([torch.tensor([0.01, 0.02, 0.03, 0.04]), torch.arange(1, 20) / 20])
I_05 = int((SEUILS - 0.5).abs().argmin())   # position du seuil 0,5


def load_config(nom):
    return json.loads((ROOT / "configs" / nom).read_text())


def load_corpus(S, F):
    """Les 225 partitions (doublons _no_repeat retirés), chacune avec son split et ses fenêtres."""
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
    return pieces


class WindowDataset(Dataset):
    """Toutes les fenêtres d'un ensemble de partitions.

    masques_fixes=False (entraînement) : un nouveau masque est tiré à chaque lecture.
    masques_fixes=True (validation)    : un masque tiré une fois pour toutes par fenêtre,
                                         pour comparer les époques sur les mêmes exercices.
    transposition=t (> 0, entraînement seulement) : chaque lecture décale la fenêtre d'un nombre
        entier de demi-tons tiré entre -t et t - 1, parmi les décalages qui gardent toutes ses notes
        sur le clavier (aucune note coupée).
    Chaque élément : (x [2, 88, L] uint8, masque [L] bool, metrique [2, L] uint8, valide [L] bool).
    """

    def __init__(self, pieces, S, F, graine, masques_fixes=False, transposition=0):
        assert not (masques_fixes and transposition), "la validation n'est jamais transposée"
        self.pieces = pieces
        self.transposition = transposition
        self.S = S
        self.max_temps = F["max_temps"]
        self.L = F["max_temps"] * S
        self.p_partiel = F["p_masque_partiel"]
        self.index = [(i, debut, fin)
                      for i, p in enumerate(pieces)
                      for debut, fin in p["fenetres"]]
        self.rng = np.random.default_rng(graine)
        self.masques = None
        if masques_fixes:
            self.masques = [self._tirer_masque(k) for k in range(len(self.index))]

    def __len__(self):
        return len(self.index)

    def _fenetre(self, k):
        i, debut, fin = self.index[k]
        x, metrique, valide, barres = make_window(self.pieces[i], debut, fin, self.S, self.max_temps)
        return x, metrique, valide, barres, fin - debut

    def _tirer_masque(self, k):
        _, _, _, barres, n = self._fenetre(k)
        return random_mask(barres, n, self.rng, self.p_partiel, self.L)

    def _transposer(self, x):
        lignes = np.flatnonzero(x[1].any(axis=1))           # hauteurs utilisées (calque de tenue)
        if len(lignes) == 0:
            return x
        t = self.transposition
        bas, haut = max(-t, -lignes[0]), min(t - 1, N_PITCHES - 1 - lignes[-1])
        d = int(self.rng.integers(bas, haut + 1))           # décalage en demi-tons (0 toujours permis)
        return np.roll(x, d, axis=1)                        # aucune note ne traverse le bord : roll = décalage

    def __getitem__(self, k):
        x, metrique, valide, barres, n = self._fenetre(k)
        if self.masques is not None:
            masque = self.masques[k]
        else:
            masque = random_mask(barres, n, self.rng, self.p_partiel, self.L)
        if self.transposition:
            x = self._transposer(x)
        return (torch.from_numpy(x), torch.from_numpy(masque),
                torch.from_numpy(metrique), torch.from_numpy(valide))


def sampling_weights(dataset, mode="racine"):
    """Poids de tirage de chaque fenêtre.

    "uniforme" : toutes les fenêtres pareil (une longue pièce pèse beaucoup) ;
    "racine"   : poids d'une fenêtre = 1 / racine(n), n = fenêtres de sa partition,
                 donc poids d'une partition proportionnel à racine(n).
    """
    n_par_piece = np.bincount([i for i, _, _ in dataset.index], minlength=len(dataset.pieces))
    if mode == "uniforme":
        poids = np.ones(len(dataset))
    elif mode == "racine":
        poids = np.array([1 / math.sqrt(n_par_piece[i]) for i, _, _ in dataset.index])
    else:
        raise ValueError(f"mode de tirage inconnu : {mode}")
    return torch.as_tensor(poids, dtype=torch.double)


def make_loaders(pieces, S, F, E):
    """DataLoader d'entraînement (tirage pondéré, masques neufs) et de validation (masques fixes)."""
    train_ds = WindowDataset([p for p in pieces if p["split"] == "train"], S, F, E["graine"],
                             transposition=E.get("transposition", 0))
    val_ds = WindowDataset([p for p in pieces if p["split"] == "validation"], S, F,
                           E["graine"] + 1, masques_fixes=True)
    sampler = WeightedRandomSampler(
        sampling_weights(train_ds, E["tirage"]),
        num_samples=len(train_ds),                      # une époque = autant de tirages que de fenêtres
        replacement=True,
        generator=torch.Generator().manual_seed(E["graine"]),
    )
    train_loader = DataLoader(train_ds, batch_size=E["taille_lot"], sampler=sampler, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=E["taille_lot"], shuffle=False, num_workers=0)
    return train_loader, val_loader


def masked_loss(logits, x, masque, valide, exclure=None):
    """Entropie croisée sur les cases cachées et valides.

    Moyenne sur chaque calque séparément, puis somme des deux calques.
    exclure : [B, 88, L] bool facultatif (étape 7) : cases d'attaque données en entrée (ancrages),
              retirées de la perte des attaques.
    Renvoie (perte totale, tenseur [2] : perte des attaques, perte de la tenue).
    """
    zone = (masque & valide).float()                                    # [B, L]
    poids = zone[:, None, None, :].expand(-1, 2, N_PITCHES, -1).clone()  # [B, 2, 88, L]
    if exclure is not None:
        poids[:, 0] *= ~exclure
    par_case = Fn.binary_cross_entropy_with_logits(logits, x.float(), reduction="none")
    somme = (par_case * poids).sum(dim=(0, 2, 3))                       # [2]
    par_calque = somme / poids.sum(dim=(0, 2, 3)).clamp(min=1)
    return par_calque.sum(), par_calque


def draw_anchors(x, masque, valide, part_max, p_aucun):
    """Ancrages d'entraînement (étape 7) : [B, 88, L] bool, de vraies attaques des colonnes cachées.

    Pour chaque fenêtre, une part tirée entre 0 et part_max des vraies attaques de la zone est révélée ;
    avec la probabilité p_aucun, aucune (le réseau doit rester bon sans ancrage).
    """
    B, device = x.shape[0], x.device
    part = torch.rand(B, device=device) * part_max
    part = torch.where(torch.rand(B, device=device) < p_aucun, torch.zeros_like(part), part)
    zone = (masque & valide)[:, None, :]
    tirage = torch.rand(x[:, 0].shape, device=device) < part[:, None, None]
    return x[:, 0].bool() & zone & tirage


def grid_densities(pieces):
    pleines = sum(p["grid"].sum(axis=(1, 2), dtype=np.int64) for p in pieces)      # [2]
    n_cases = sum(p["T"] for p in pieces) * N_PITCHES
    return (pleines / n_cases).tolist()


def init_output_bias(model, densites):
    """Règle le biais de la couche de sortie pour que le réseau parte de la densité moyenne.

    Sans cela, il part de 50 % partout et passe ses premiers pas à descendre vers « presque
    jamais de note », puis reste longtemps sur ce plateau. sigmoid(log(d / (1 - d))) = d.
    """
    with torch.no_grad():
        for calque, d in enumerate(densites):
            model.sortie.bias[calque * N_PITCHES:(calque + 1) * N_PITCHES] = math.log(d / (1 - d))


def entropy(p):
    return -(p * math.log(p) + (1 - p) * math.log(1 - p))


def reference_losses(loader):
    pleines = torch.zeros(2)
    n_cases = 0
    for x, masque, metrique, valide in loader:
        zone = (masque & valide).float()
        pleines += (x.float() * zone[:, None, None, :]).sum(dim=(0, 2, 3))
        n_cases += zone.sum().item() * N_PITCHES
    densites = (pleines / n_cases).tolist()
    return {"densite_attaques": densites[0], "densite_tenue": densites[1],
            "perte_attaques": entropy(densites[0]), "perte_tenue": entropy(densites[1])}


@torch.no_grad()
def evaluate(model, loader, device):
    """Mesures sur un jeu de validation : pertes, précision / rappel / F1 des attaques, densité."""
    model.eval()
    seuils = SEUILS.to(device)
    somme_perte = torch.zeros(2, device=device)
    n_cases = torch.zeros((), device=device)
    vp = torch.zeros(len(SEUILS), device=device)        # vrais positifs, un par seuil
    fp = torch.zeros(len(SEUILS), device=device)        # faux positifs
    n_vrais = torch.zeros((), device=device)            # attaques réelles dans les zones cachées
    somme_proba = torch.zeros((), device=device)        # attaques « attendues » par le réseau
    for lot in loader:
        x, masque, metrique, valide = [t.to(device) for t in lot]
        logits = model(x, masque, metrique, valide)
        zone = masque & valide                                          # [B, L]
        par_case = Fn.binary_cross_entropy_with_logits(logits, x.float(), reduction="none")
        somme_perte += (par_case * zone[:, None, None, :]).sum(dim=(0, 2, 3))
        n_cases += zone.sum() * N_PITCHES

        z = zone[:, None, :].expand(-1, N_PITCHES, -1)                  # [B, 88, L]
        proba = torch.sigmoid(logits[:, 0])[z]                          # attaques des cases cachées
        vrai = x[:, 0][z].bool()
        pred = proba[None, :] >= seuils[:, None]                        # [23, N]
        vp += (pred & vrai).sum(dim=1)
        fp += (pred & ~vrai).sum(dim=1)
        n_vrais += vrai.sum()
        somme_proba += proba.sum()

    vp, fp, n_vrais = vp.cpu(), fp.cpu(), n_vrais.item()
    precision = vp / (vp + fp).clamp(min=1)
    rappel = vp / max(n_vrais, 1)
    f1 = 2 * precision * rappel / (precision + rappel).clamp(min=1e-12)
    ib = int(f1.argmax())
    pertes = (somme_perte / n_cases.clamp(min=1)).tolist()
    return {
        "perte": pertes[0] + pertes[1],
        "perte_attaques": pertes[0],
        "perte_tenue": pertes[1],
        "precision_05": precision[I_05].item(),
        "rappel_05": rappel[I_05].item(),
        "f1_05": f1[I_05].item(),
        "meilleur_seuil": SEUILS[ib].item(),
        "precision_meilleur": precision[ib].item(),
        "rappel_meilleur": rappel[ib].item(),
        "f1_meilleur": f1[ib].item(),
        "densite": somme_proba.item() / max(n_vrais, 1),
    }


def train_one_epoch(model, loader, opt, device, ecretage, ancrages=None):
    """Une époque : pour chaque lot, prédire, mesurer l'erreur sur la zone cachée, corriger.
    ancrages : {"part_max", "p_aucun"} ; utilisé seulement si le réseau lit un calque d'ancrages."""
    model.train()
    total = 0.0
    barre = tqdm(loader, leave=False, desc="entraînement")
    for k, lot in enumerate(barre, start=1):
        x, masque, metrique, valide = [t.to(device) for t in lot]
        anc = None
        if getattr(model, "ancrages", False):
            anc = draw_anchors(x, masque, valide, ancrages["part_max"], ancrages["p_aucun"])
        logits = model(x, masque, metrique, valide, anc)
        perte, _ = masked_loss(logits, x, masque, valide, exclure=anc)
        opt.zero_grad()
        perte.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), ecretage)
        opt.step()
        total += perte.item()
        barre.set_postfix(perte=f"{total / k:.4f}")
    return total / len(loader)


def run_name(M, E, suffixe=""):
    t = E.get("transposition", 0)
    transpo = f"_t{t}" if t else ""                     # run sans transposition : nom inchangé
    anc = "_a" if M.get("ancrages") else ""             # réseau qui lit un calque d'ancrages (étape 7)
    return f"{M['type']}_l{M['largeur']}_c{M['n_couches']}_s{E['graine']}{transpo}{anc}{suffixe}"


def context_windows(dataset):
    """Fenêtres (à masques fixes) dont la zone cachée est d'un seul bloc d'au moins une mesure,
    avec du contexte visible des deux côtés. Renvoie la liste des numéros de fenêtre."""
    ks = []
    for k in range(len(dataset)):
        _, masque, metrique, valide = dataset[k]
        z = np.flatnonzero((masque & valide).numpy())
        barres = np.flatnonzero(metrique[0].numpy())
        n = int(valide.sum())
        if (len(z) and z[-1] - z[0] + 1 == len(z) and z[0] in barres
                and z[0] > 0 and z[-1] + 1 < n and (z[-1] + 1 in barres or z[-1] + 1 == n)):
            ks.append(k)
    return ks


@torch.no_grad()
def context_losses(model, dataset, ks, device, taille_lot=64):
    """Perte des attaques dans la zone cachée, selon ce qu'on cache en plus.

    "tout" : contexte complet ; "prefixe" / "suffixe" : ce côté caché aussi ;
    "les_deux" : les deux côtés cachés (il ne reste que la métrique). L'écart entre "les_deux"
    et "tout" mesure ce que le réseau tire du contexte.
    """
    model.eval()
    somme = {c: 0.0 for c in ("tout", "prefixe", "suffixe", "les_deux")}
    cases = 0
    for a in range(0, len(ks), taille_lot):
        lot = [dataset[k] for k in ks[a:a + taille_lot]]
        x, masque, metrique, valide = (torch.stack(t).to(device) for t in zip(*lot))
        zone = masque & valide
        colonne = torch.arange(masque.shape[1], device=device)
        debut = torch.where(zone, colonne, masque.shape[1]).min(dim=1).values[:, None]
        fin = torch.where(zone, colonne, -1).max(dim=1).values[:, None]
        avant, apres = (colonne < debut) & valide, (colonne > fin) & valide
        cases += int(zone.sum()) * N_PITCHES
        for c, m in (("tout", masque), ("prefixe", masque | avant),
                     ("suffixe", masque | apres), ("les_deux", masque | avant | apres)):
            logits = model(x, m, metrique, valide)[:, 0]               # attaques [B, 88, L]
            perte = Fn.binary_cross_entropy_with_logits(logits, x[:, 0].float(), reduction="none")
            somme[c] += float((perte * zone[:, None, :]).sum())
    return {c: v / cases for c, v in somme.items()}


def fit(model, train_loader, val_loader, M, E, device, nom, max_epoques=None):
    """Boucle complète : époques, validation, meilleur modèle gardé, arrêt si plus de progrès.

    Écrit checkpoints/<nom>.pt (meilleur modèle) et results/entrainement/<nom>.json (historique),
    mis à jour à chaque époque : une run interrompue garde ce qu'elle a déjà fait.
    """
    max_epoques = max_epoques or E["max_epoques"]
    opt = torch.optim.Adam(model.parameters(), lr=E["lr"])
    chemin_modele = ROOT / "checkpoints" / f"{nom}.pt"
    chemin_hist = ROOT / "results" / "entrainement" / f"{nom}.json"
    chemin_modele.parent.mkdir(parents=True, exist_ok=True)
    chemin_hist.parent.mkdir(parents=True, exist_ok=True)

    historique = []
    meilleure = float("inf")
    sans_progres = 0
    for epoque in range(1, max_epoques + 1):
        t0 = time.perf_counter()
        perte_train = train_one_epoch(model, train_loader, opt, device, E["ecretage"], E.get("ancrages"))
        mesures = evaluate(model, val_loader, device)
        duree = time.perf_counter() - t0

        ligne = {"epoque": epoque, "perte_train": perte_train, **mesures, "duree_s": duree}
        historique.append(ligne)
        ameliore = mesures["perte"] < meilleure
        print(f"époque {epoque:2d} | train {perte_train:.4f} | val {mesures['perte']:.4f} "
              f"(att. {mesures['perte_attaques']:.4f}, ten. {mesures['perte_tenue']:.4f}) | "
              f"F1 0,5 {mesures['f1_05']:.3f} | F1 {mesures['f1_meilleur']:.3f} "
              f"(seuil {mesures['meilleur_seuil']:.2f}) | densité {mesures['densite']:.2f} | "
              f"{duree / 60:.1f} min" + ("  *" if ameliore else ""))

        if ameliore:
            meilleure = mesures["perte"]
            sans_progres = 0
            torch.save({"modele": model.state_dict(), "config_modele": M,
                        "config_entrainement": E, "epoque": epoque, "validation": mesures},
                       chemin_modele)
        else:
            sans_progres += 1
        chemin_hist.write_text(json.dumps(
            {"nom": nom, "config_modele": M, "config_entrainement": E, "historique": historique},
            indent=2, ensure_ascii=False))
        if sans_progres >= E["patience"]:
            print(f"arrêt : pas de progrès en validation depuis {E['patience']} époques")
            break
    return historique