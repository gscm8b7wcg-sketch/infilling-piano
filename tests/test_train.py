import torch

import numpy as np

from infilling.train import WindowDataset, draw_anchors, masked_loss, run_name


def lot_invente(B=4, L=192):
    g = torch.Generator().manual_seed(0)
    x = (torch.rand(B, 2, 88, L, generator=g) < 0.05).to(torch.uint8)
    masque = torch.zeros(B, L, dtype=torch.bool)
    masque[:, 48:96] = True
    valide = torch.zeros(B, L, dtype=torch.bool)
    valide[:, :144] = True
    logits = torch.randn(B, 2, 88, L, generator=g)
    return x, masque, valide, logits


def test_perte_ignore_le_visible():
    x, masque, valide, logits = lot_invente()
    ref, _ = masked_loss(logits, x, masque, valide)
    autre = logits.clone()
    autre[..., :48] = 100.0                      
    autre[..., 150:] = -100.0              
    perte, _ = masked_loss(autre, x, masque, valide)
    assert torch.equal(perte, ref)


def test_perte_reagit_au_cache():
    x, masque, valide, logits = lot_invente()
    ref, _ = masked_loss(logits, x, masque, valide)
    autre = logits.clone()
    autre[..., 60] = 100.0
    perte, _ = masked_loss(autre, x, masque, valide)
    assert not torch.equal(perte, ref)


def test_prediction_parfaite():
    x, masque, valide, _ = lot_invente()
    logits = (x.float() * 2 - 1) * 30         
    perte, par_calque = masked_loss(logits, x, masque, valide)
    assert par_calque.shape == (2,)
    assert perte.item() < 1e-6


def piece_inventee(bas, haut):
    """Une pièce de 4 mesures de 4/4 (192 colonnes), notes entre les lignes bas et haut."""
    grid = np.zeros((2, 88, 192), dtype=np.uint8)
    for c in range(0, 192, 12):
        ligne = bas + (c // 12) % (haut - bas + 1)
        grid[0, ligne, c] = 1
        grid[1, ligne, c:c + 6] = 1
    return {"grid": grid, "debuts_mesure": [0, 48, 96, 144, 192], "fenetres": [(0, 192)]}


def test_transposition():
    F = {"max_temps": 16, "p_masque_partiel": 0.5}
    p = piece_inventee(40, 50)
    ds = WindowDataset([p], 12, F, graine=0, transposition=6)
    decalages = set()
    for _ in range(200):
        x, masque, metrique, valide = ds[0]
        lignes = np.flatnonzero(x[1].numpy().any(axis=1))
        decalages.add(int(lignes[0]) - 40)
        assert int(x[0].sum()) == int(p["grid"][0].sum())          # aucune note perdue
        assert torch.equal(x[1] >= x[0], torch.ones_like(x[0], dtype=torch.bool))
    assert decalages == set(range(-6, 6))                          # les 12 décalages, de -6 à +5

    bord = piece_inventee(0, 10)                                   # notes tout en bas du clavier
    ds = WindowDataset([bord], 12, F, graine=0, transposition=6)
    for _ in range(100):
        x = ds[0][0]
        assert int(x[0].sum()) == int(bord["grid"][0].sum())
        assert np.flatnonzero(x[1].numpy().any(axis=1))[0] >= 0

    sans = WindowDataset([p], 12, F, graine=0)                     # transposition=0 : grille intacte
    assert np.array_equal(sans[0][0].numpy(), p["grid"])


def test_nom_de_run():
    M = {"type": "gru", "largeur": 256, "n_couches": 2}
    assert run_name(M, {"graine": 0}) == "gru_l256_c2_s0"
    assert run_name(M, {"graine": 0, "transposition": 0}) == "gru_l256_c2_s0"
    assert run_name(M, {"graine": 0, "transposition": 6}, "_essai") == "gru_l256_c2_s0_t6_essai"
    Ma = {"type": "transformer", "largeur": 192, "n_couches": 4, "ancrages": True}
    assert run_name(Ma, {"graine": 0, "transposition": 6}) == "transformer_l192_c4_s0_t6_a"


def test_ancrages_d_entrainement():
    torch.manual_seed(0)
    x = (torch.rand(8, 2, 88, 192) < 0.05).to(torch.uint8)
    masque = torch.zeros(8, 192, dtype=torch.bool)
    masque[:, 48:96] = True
    valide = torch.ones(8, 192, dtype=torch.bool)
    a = draw_anchors(x, masque, valide, part_max=0.25, p_aucun=0.33)
    assert a.shape == (8, 88, 192)
    assert not (a & ~x[:, 0].bool()).any()                     # seulement de vraies attaques
    assert not a[:, :, ~masque[0]].any()                       # seulement dans la zone cachée
    assert a.any()
    # la perte des attaques ignore les cases d'ancrage : les changer ne change rien
    logits = torch.randn(8, 2, 88, 192)
    l2 = logits.clone()
    l2[:, 0][a] += 5.0
    assert torch.allclose(masked_loss(logits, x, masque, valide, exclure=a)[0],
                          masked_loss(l2, x, masque, valide, exclure=a)[0])
    # sans exclusion : même perte qu'avant l'étape 7
    assert torch.allclose(masked_loss(logits, x, masque, valide)[0],
                          masked_loss(logits, x, masque, valide, exclure=torch.zeros_like(a))[0])


if __name__ == "__main__":
    test_transposition()
    test_nom_de_run()
    test_ancrages_d_entrainement()
    test_perte_ignore_le_visible()
    test_perte_reagit_au_cache()
    test_prediction_parfaite()
    print("test_train : OK")