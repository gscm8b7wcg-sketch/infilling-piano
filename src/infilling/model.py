import json

import torch
from torch import nn

from infilling.data import ROOT
from infilling.representation import N_PITCHES

N_CALQUES = 2                                   # 0 = attaques, 1 = tenue
N_CANAUX_EXTRA = 4                              # masque (1) + metrique (2) + valide (1)


def load_model_config(nom="modele.json"):
    return json.loads((ROOT / "configs" / nom).read_text())


def choose_device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def prepare_input(x, masque, metrique, valide, ancrages=None):
    """Construit l'entrée du réseau, colonne par colonne.

    x        : [B, 2, 88, L]  grille complète (0/1, uint8 ou float)
    masque   : [B, L]         True = colonne cachée
    metrique : [B, 2, L]      débuts de mesure, débuts de temps
    valide   : [B, L]         True = vraie colonne, False = remplissage
    ancrages : [B, 88, L]     facultatif (étape 7) : attaques imposées dans les colonnes cachées ;
                              ajoute 88 canaux (gardés seulement dans les colonnes cachées)
    Renvoie  : [B, L, 180]    float32 ([B, L, 268] avec ancrages)

    le réseau ne voit jamais ce qu'il doit deviner (sauf les ancrages, qui sont donnés).
    """
    B, C, P, L = x.shape
    masque = masque.bool()
    visible = (~masque).float()                          # [B, L] : 1 = visible
    x_vis = x.float() * visible[:, None, None, :]        # cases cachées -> 0
    grille = x_vis.reshape(B, C * P, L)                  # [B, 176, L] : calque 0 puis calque 1
    canaux = torch.cat(
        [
            grille,                                      
            masque.float()[:, None, :],                  
            metrique.float(),                            
            valide.float()[:, None, :],                  
        ],
        dim=1,
    )
    if ancrages is not None:
        canaux = torch.cat([canaux, ancrages.float() * masque.float()[:, None, :]], dim=1)
    return canaux.transpose(1, 2).contiguous()           # [B, L, 180] : une ligne par colonne


class InfillGRU(nn.Module):

    def __init__(self, n_entree=180, largeur=256, n_couches=2, dropout=0.1):
        super().__init__()
        self.n_sortie = N_CALQUES * N_PITCHES             # 176
        self.entree = nn.Sequential(nn.Linear(n_entree, largeur), nn.ReLU())
        self.gru = nn.GRU(
            input_size=largeur,
            hidden_size=largeur,
            num_layers=n_couches,
            batch_first=True,                             # tenseurs [B, L, ...]
            bidirectional=True,
            dropout=dropout if n_couches > 1 else 0.0,    # entre les couches seulement
        )
        self.sortie = nn.Linear(2 * largeur, self.n_sortie)

    ancrages = False                                      # le GRU ne lit pas de calque d'ancrages

    def forward(self, x, masque, metrique, valide, ancrages=None):
        h = prepare_input(x, masque, metrique, valide)    # [B, L, 180]
        h = self.entree(h)                                # [B, L, 256]
        h, _ = self.gru(h)                                # [B, L, 512] (deux sens collés)
        logits = self.sortie(h)                           # [B, L, 176]
        B, L, _ = logits.shape
        logits = logits.reshape(B, L, N_CALQUES, N_PITCHES)
        return logits.permute(0, 2, 3, 1)                 # [B, 2, 88, L], même rangement que x


class InfillTransformer(nn.Module):
    """Encodeur transformer : chaque colonne regarde directement toutes les autres (attention).

    Même entrée [B, L, 180] et même sortie [B, 2, 88, L] que InfillGRU.
    Position : un vecteur appris par colonne, ajouté à l'entrée.
    Les colonnes de remplissage (valide = False) ne sont jamais regardées.
    """

    def __init__(self, n_entree=180, largeur=192, n_couches=4, n_tetes=4, ff=768, dropout=0.1,
                 longueur_max=192, ancrages=False):
        super().__init__()
        self.ancrages = ancrages                          # étape 7 : lit un calque d'ancrages en plus
        self.n_sortie = N_CALQUES * N_PITCHES             # 176
        self.entree = nn.Linear(n_entree, largeur)
        self.position = nn.Parameter(torch.randn(1, longueur_max, largeur) * 0.02)
        couche = nn.TransformerEncoderLayer(
            d_model=largeur,
            nhead=n_tetes,
            dim_feedforward=ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,                             # tenseurs [B, L, ...]
            norm_first=True,                              # normalisation avant chaque bloc : plus stable
        )
        self.encodeur = nn.TransformerEncoder(couche, n_couches, enable_nested_tensor=False)
        self.norme = nn.LayerNorm(largeur)                # avec norm_first, la dernière sortie n'est pas normalisée
        self.sortie = nn.Linear(largeur, self.n_sortie)

    def forward(self, x, masque, metrique, valide, ancrages=None):
        if self.ancrages and ancrages is None:
            ancrages = torch.zeros_like(x[:, 0])          # aucun ancrage
        h = prepare_input(x, masque, metrique, valide,
                          ancrages if self.ancrages else None)   # [B, L, 180] ou [B, L, 268]
        L = h.shape[1]
        h = self.entree(h) + self.position[:, :L]         # [B, L, 192]
        h = self.encodeur(h, src_key_padding_mask=~valide.bool())   # True = colonne ignorée
        logits = self.sortie(self.norme(h))               # [B, L, 176]
        B = logits.shape[0]
        logits = logits.reshape(B, L, N_CALQUES, N_PITCHES)
        return logits.permute(0, 2, 3, 1)                 # [B, 2, 88, L]


## Construit le réesau décrit par la config 
def build_model(cfg):
    ancrages = cfg.get("ancrages", False)
    attendu = N_CALQUES * N_PITCHES + N_CANAUX_EXTRA + (N_PITCHES if ancrages else 0)
    assert cfg["n_entree"] == attendu, (
        f"n_entree = {cfg['n_entree']}, attendu {attendu} (176 cases + masque + metrique + valide"
        f"{' + 88 ancrages' if ancrages else ''})"
    )
    assert not (ancrages and cfg["type"] != "transformer"), "ancrages : transformer seulement"
    if cfg["type"] == "gru":
        return InfillGRU(cfg["n_entree"], cfg["largeur"], cfg["n_couches"], cfg["dropout"])
    if cfg["type"] == "transformer":
        return InfillTransformer(cfg["n_entree"], cfg["largeur"], cfg["n_couches"], cfg["n_tetes"],
                                 cfg["ff"], cfg["dropout"], ancrages=ancrages)
    raise ValueError(f"type de réseau inconnu : {cfg['type']}")

## Nombre de reglages 
def count_parameters(model):
    return sum(p.numel() for p in model.parameters())