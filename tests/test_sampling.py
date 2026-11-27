import numpy as np
import torch

from infilling.model import InfillGRU
from infilling.sampling import clean_holds, reveal_schedule, sample_variants, shared_attacks


def fenetre_inventee(L=192):
    g = torch.Generator().manual_seed(0)
    x = (torch.rand(2, 88, L, generator=g) < 0.05).to(torch.uint8)
    x[1] |= x[0]
    masque = torch.zeros(L, dtype=torch.bool)
    masque[48:96] = True
    metrique = torch.zeros(2, L, dtype=torch.uint8)
    metrique[0, ::48] = 1
    metrique[1, ::12] = 1
    valide = torch.zeros(L, dtype=torch.bool)
    valide[:144] = True
    return x, masque, metrique, valide


def petit_modele():
    torch.manual_seed(0)
    return InfillGRU(largeur=32, n_couches=2, dropout=0.0).eval()


def test_calendrier():
    assert reveal_schedule(48, 8) == [6] * 8
    assert sum(reveal_schedule(10, 8)) == 10
    assert reveal_schedule(3, 8) == [1, 1, 1]
    assert reveal_schedule(48, 1) == [48]


def test_visible_inchange_et_attaque_tenue():
    x, masque, metrique, valide = fenetre_inventee()
    for n_passes, tenue in ((1, "seuil"), (8, "tirage"), (None, "tirage")):
        v = sample_variants(petit_modele(), x, masque, metrique, valide, n_variantes=3,
                            n_passes=n_passes, tenue=tenue)
        assert v.shape == (3, 2, 88, 192) and v.dtype == torch.uint8
        assert torch.equal(v[..., ~masque], x[None].repeat(3, 1, 1, 1)[..., ~masque])
        assert torch.all(v[:, 1] >= v[:, 0])                     # attaque => tenue
        assert v[:, 0][..., masque].sum() > 0                    # le réseau non entraîné écrit des notes


def test_meme_graine_meme_variante():
    x, masque, metrique, valide = fenetre_inventee()
    m = petit_modele()
    a = sample_variants(m, x, masque, metrique, valide, graine=3)
    b = sample_variants(m, x, masque, metrique, valide, graine=3)
    c = sample_variants(m, x, masque, metrique, valide, graine=4)
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_tenue_orpheline_retiree():
    g = torch.zeros(1, 2, 88, 10, dtype=torch.uint8)
    zone = np.zeros(10, dtype=bool)
    zone[2:8] = True
    g[0, 1, 5, 3:6] = 1                     # tenue sans attaque : retirée
    g[0, 0, 7, 4] = 1                       # attaque sans tenue : tenue ajoutée
    g[0, 1, 7, 5:7] = 1                     # puis la note continue
    g[0, 1, 9, 0:4] = 1                     # note visible qui entre dans la zone : gardée
    clean_holds(g, zone)
    assert g[0, 1, 5].sum() == 0
    assert g[0, 1, 7].tolist() == [0, 0, 0, 0, 1, 1, 1, 0, 0, 0]
    assert g[0, 1, 9].tolist() == [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]


def test_attaques_communes():
    a = torch.zeros(2, 88, 4, dtype=torch.uint8)
    b = a.clone()
    a[0, 10, 1] = a[0, 20, 2] = 1
    b[0, 10, 1] = 1
    zone = np.array([False, True, True, False])
    assert abs(shared_attacks(a, b, zone) - 2 / 3) < 1e-9
    assert shared_attacks(a, a, zone) == 1.0


if __name__ == "__main__":
    test_calendrier()
    test_visible_inchange_et_attaque_tenue()
    test_meme_graine_meme_variante()
    test_tenue_orpheline_retiree()
    test_attaques_communes()
    print("test_sampling : OK")
