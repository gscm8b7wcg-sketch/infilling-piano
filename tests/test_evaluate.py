import numpy as np
import torch

from infilling.evaluate import (TEST_MESURES, diversity, neighbour_copy, random_notes, summarize,
                                variant_measures)


def fenetre_inventee(L=192):
    g = torch.Generator().manual_seed(0)
    x = (torch.rand(2, 88, L, generator=g) < 0.05).to(torch.uint8)
    x[1] |= x[0]
    masque = torch.zeros(L, dtype=torch.bool)
    masque[48:96] = True                                     # mesure 2 cachée
    metrique = torch.zeros(2, L, dtype=torch.uint8)
    metrique[0, ::48] = 1
    metrique[1, ::12] = 1
    valide = torch.zeros(L, dtype=torch.bool)
    valide[:144] = True
    return x, masque, metrique, valide


def test_recopie_de_la_voisine():
    x, masque, metrique, valide = fenetre_inventee()
    g = neighbour_copy(x, masque, metrique, valide)[0]
    assert torch.equal(g[0, :, 48:96], x[0, :, 0:48])                    # attaques de la mesure 1 recopiées
    assert torch.equal(g[:, :, :48], x[:, :, :48]) and torch.equal(g[:, :, 96:], x[:, :, 96:])
    assert torch.all(g[1] >= g[0])                                       # attaque => tenue


def test_notes_au_hasard():
    x, masque, metrique, valide = fenetre_inventee()
    zone = (masque & valide).numpy()
    v = random_notes(x, masque, valide, 3, np.random.default_rng(0))
    assert v.shape == (3, 2, 88, 192)
    assert torch.equal(v[:, :, :, ~torch.from_numpy(zone)], x[None].repeat(3, 1, 1, 1)[:, :, :, ~torch.from_numpy(zone)])
    assert torch.all(v[:, 1] >= v[:, 0])
    dens = float(v[:, 0][..., torch.from_numpy(zone)].float().mean())
    assert abs(dens - float(x[0][:, ~torch.from_numpy(zone) & valide].float().mean())) < 0.01   # bonne densité
    assert not torch.equal(v[0], v[1])


def test_diversite():
    x, masque, _, valide = fenetre_inventee()
    zone = (masque & valide).numpy()
    assert diversity([x, x, x], zone) == 0.0
    y = x.clone()
    y[0][:, zone] = 0
    y[0][0, 50] = 1                                                      # aucune attaque commune avec x
    assert diversity([x, y], zone) == 1.0
    assert np.isnan(diversity([x], zone))


def test_mesures_avec_fonctions_et_resume():
    x, masque, metrique, valide = fenetre_inventee()

    class Jeu:
        def __getitem__(self, k):
            return x, masque, metrique, valide

    methodes = {"recopie": lambda x, m, me, v, k: neighbour_copy(x, m, me, v),
                "original x2": lambda x, m, me, v, k: x[None].repeat(2, 1, 1, 1)}
    r = variant_measures(methodes, Jeu(), [0, 1])
    assert r["original x2"]["communes"] == 1.0 and r["original x2"]["diversité"] == 0.0
    assert np.isnan(r["recopie"]["diversité"])                           # une seule variante
    s = summarize([r, r, r], ["original", *methodes])
    assert set(s["recopie"]) == set(TEST_MESURES) and s["original x2"]["communes"] == (1.0, 0.0)


if __name__ == "__main__":
    test_recopie_de_la_voisine()
    test_notes_au_hasard()
    test_diversite()
    test_mesures_avec_fonctions_et_resume()
    print("test_evaluate : OK")
