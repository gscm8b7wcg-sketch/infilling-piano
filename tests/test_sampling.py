import numpy as np
import torch

from infilling.model import InfillGRU
from infilling.sampling import (chain_grids, choose_column, clean_holds, density_shift, hidden_measures,
                                quantize_to_reference, reveal_schedule, rhythm_columns, sample_variants, shared_attacks)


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



def test_bout_a_bout():
    S = 4
    # 2 mesures à 3/4 puis 1 mesure à 2/4 : la mesure vide doit faire 3 temps et redire 3/4
    beats = [{"time": 0.0, "type": t, "timesig": s, "key": k}
             for t, s, k in [("db", "3/4", 2), ("b", None, None), ("b", None, None),
                             ("db", None, None), ("b", None, None), ("b", None, None),
                             ("db", "2/4", None), ("b", None, None)]]
    n = len(beats) * S
    rng = np.random.default_rng(0)
    grilles = [(rng.random((2, 88, n)) < 0.1).astype(np.uint8) for _ in range(3)]
    g, temps = chain_grids(grilles, beats, S, mesures_vides=2)
    vide = 2 * 3 * S
    assert g.shape == (2, 88, 3 * n + 2 * vide) and len(temps) * S == g.shape[2]
    for i, gr in enumerate(grilles):
        a = i * (n + vide)
        assert np.array_equal(g[:, :, a:a + n], gr)                    # chaque morceau à sa place
        if i:
            assert not g[:, :, a - vide:a].any()                       # les mesures vides sont vides
            assert temps[a // S - 6]["timesig"] == "3/4"               # la mesure vide redit 3/4
            assert temps[a // S]["timesig"] == "3/4" and temps[a // S]["key"] == 2
    assert [b["type"] for b in temps[len(beats):len(beats) + 6]] == ["db", "b", "b"] * 2


def sans_demi_ton(colonne_bool):
    """True si aucune paire de notes de la colonne n'est à un demi-ton (toutes octaves)."""
    cl = set((np.flatnonzero(colonne_bool) % 12).tolist())
    return all((c + 1) % 12 not in cl for c in cl)


def test_colonne_une_par_une():
    g = torch.Generator().manual_seed(0)
    p = torch.full((88,), 0.1)
    for _ in range(50):
        c = choose_column(p, 3, torch.zeros(88, dtype=torch.bool), g)
        assert int(c.sum()) == 3 and sans_demi_ton(c.numpy())
    sonne = torch.zeros(88, dtype=torch.bool)
    sonne[40] = True                                           # une note tenue
    for _ in range(50):
        c = choose_column(p, 4, sonne, g)
        assert sans_demi_ton((c | sonne).numpy())              # rien à un demi-ton de la note tenue
    p_seul = torch.zeros(88)
    p_seul[[40, 41]] = 0.5                                     # deux touches voisines seulement
    assert int(choose_column(p_seul, 2, torch.zeros(88, dtype=torch.bool), g).sum()) == 1


def test_variantes_une_par_une():
    x, masque, metrique, valide = fenetre_inventee()
    v = sample_variants(petit_modele(), x, masque, metrique, valide, n_variantes=3, colonne="une_par_une")
    assert torch.equal(v[..., ~masque], x[None].repeat(3, 1, 1, 1)[..., ~masque])
    assert torch.all(v[:, 1] >= v[:, 0])
    assert v[:, 0][..., masque].sum() > 0
    zone = np.flatnonzero((masque & valide).numpy())
    assert all(sans_demi_ton(v[i, 0, :, c].numpy()) for i in range(3) for c in zone)


def test_ancrages_respectes():
    x, masque, metrique, valide = fenetre_inventee()            # zone : colonnes 48 à 95
    ancrages = [(60, 50, 6), (72, 60, 80)]                       # la 2e déborde : coupée à la colonne 95
    for colonne in ("independante", "une_par_une"):
        v = sample_variants(petit_modele(), x, masque, metrique, valide, n_variantes=4,
                            colonne=colonne, ancrages=ancrages, graine=1)
        assert torch.equal(v[..., ~masque], x[None].repeat(4, 1, 1, 1)[..., ~masque])
        for h, c, d in ancrages:
            q, fin = h - 21, min(c + d, 96)
            assert torch.all(v[:, 0, q, c] == 1)                       # attaque imposée
            assert torch.all(v[:, 1, q, c:fin] == 1)                   # tenue sur toute la durée
            assert torch.all(v[:, 0, q, c + 1:fin] == 0)               # pas de nouvelle attaque pendant la note
        if colonne == "une_par_une":
            assert all(sans_demi_ton(v[i, 0, :, 50].numpy()) for i in range(4))
    from infilling.model import InfillTransformer                  # réseau qui lit les ancrages
    torch.manual_seed(0)
    m = InfillTransformer(n_entree=268, largeur=32, n_couches=2, n_tetes=4, ff=64, ancrages=True).eval()
    v = sample_variants(m, x, masque, metrique, valide, n_variantes=4, ancrages=ancrages, graine=1)
    for h, c, d in ancrages:
        assert torch.all(v[:, 0, h - 21, c] == 1) and torch.all(v[:, 1, h - 21, c:min(c + d, 96)] == 1)


def test_ancrages_tires_dans_l_original():
    from infilling.evaluate import anchors_from_original
    x, masque, metrique, valide = fenetre_inventee()
    zone = (masque & valide).numpy()
    barres = np.flatnonzero(metrique[0].numpy())
    a = anchors_from_original(x, zone, barres, 2, np.random.default_rng(0))
    assert len(a) == 2 and all(48 <= c < 96 and x[0, h - 21, c] == 1 for h, c, _ in a)
    assert anchors_from_original(x, zone, barres, 0, np.random.default_rng(0)) == []


def test_cran_de_densite():
    logits = torch.randn(88, 48) - 3
    for budget in (0.5, 5, 20, 100):
        s = density_shift(logits, budget)
        assert abs(float(torch.sigmoid(logits + s).sum()) - budget) < 1e-3
    s = density_shift(logits, 10)
    assert torch.equal((logits + s).argsort(), logits.argsort())          # même ordre de préférence


def test_mesures_cachees():
    _, masque, metrique, valide = fenetre_inventee()
    m = hidden_measures(metrique, (masque & valide).numpy())
    assert len(m) == 1 and m[0].sum() == 48 and m[0][48] and not m[0][47]
    masque2 = torch.zeros(192, dtype=torch.bool)
    masque2[60:110] = True                                                # à cheval sur deux mesures
    m2 = hidden_measures(metrique, (masque2 & valide).numpy())
    assert [int(c.sum()) for c in m2] == [36, 14]


def test_densite_respectee():
    x, masque, metrique, valide = fenetre_inventee()
    masque = torch.zeros(192, dtype=torch.bool)
    masque[48:144] = True                                                 # deux mesures cachées
    zone = (masque & valide).numpy()
    mesures = hidden_measures(metrique, zone)
    modele = petit_modele()
    sans = sample_variants(modele, x, masque, metrique, valide, n_variantes=4, graine=1)
    assert torch.equal(sans, sample_variants(modele, x, masque, metrique, valide, n_variantes=4, graine=1,
                                             densite=None))
    for voulu in ([5, 40], [30, 10]):
        v = sample_variants(modele, x, masque, metrique, valide, n_variantes=8, densite=voulu, graine=2)
        obtenu = np.array([[int(g[0][:, cols].sum()) for cols in mesures] for g in v]).mean(axis=0)
        assert np.all(np.abs(obtenu - voulu) <= 0.2 * np.array(voulu) + 2), (voulu, obtenu)
    v = sample_variants(modele, x, masque, metrique, valide, n_variantes=4, densite=[0, 0], graine=3)
    assert int(v[:, 0][..., torch.from_numpy(zone)].sum()) == 0
    anc = [(60, 50, 3), (64, 100, 2)]
    v = sample_variants(modele, x, masque, metrique, valide, n_variantes=4, densite=[1, 1], ancrages=anc, graine=4)
    assert all(int(g[0][:, cols].sum()) == 1 for g in v for cols in mesures)       # les ancrages seuls
    try:
        sample_variants(modele, x, masque, metrique, valide, densite=[5])
        raise AssertionError("un nombre par mesure cachée est exigé")
    except AssertionError as e:
        assert "densite" in str(e)


def test_rythme_d_une_mesure():
    from infilling.evaluate import neighbour_sources
    x, masque, metrique, valide = fenetre_inventee()                     # mesure 2 cachée (colonnes 48-95)
    zone = (masque & valide).numpy()
    x = x.clone()
    x[0, :, 0:48] = 0
    x[0, 40, 0:48:6] = 1                                                  # mesure 1 : une note toutes les 6 cases
    regle, permis = rhythm_columns(x, metrique, valide, zone, [1])
    assert int(regle.sum()) == 48 and torch.equal(torch.nonzero(permis).flatten(), torch.arange(48, 96, 6))
    assert neighbour_sources(metrique, valide, zone) == [1]
    modele = petit_modele()
    v = sample_variants(modele, x, masque, metrique, valide, n_variantes=4, rythme=[1], graine=5)
    jouees = v[:, 0, :, 48:96].bool().any(dim=1)                          # [N, 48]
    assert torch.all(jouees == permis[48:96])                             # exactement les instants de la source
    assert torch.equal(sample_variants(modele, x, masque, metrique, valide, n_variantes=2, graine=5),
                       sample_variants(modele, x, masque, metrique, valide, n_variantes=2, graine=5, rythme=[None]))
    assert sample_variants(modele, x, masque, metrique, valide, n_variantes=1, rythme=[3]).shape[0] == 1
    for mauvais in ([2], [1, 3], [4]):                                    # cachée, mauvais nombre, absente
        try:
            sample_variants(modele, x, masque, metrique, valide, rythme=mauvais)
            raise RuntimeError("source de rythme invalide acceptée")
        except AssertionError as e:
            assert "rythme" in str(e)


def test_alignement_sur_l_original():
    from infilling.representation import grid_to_notes
    x, masque, _, valide = fenetre_inventee()
    zone = (masque & valide).numpy()
    v = torch.zeros(2, 88, 192, dtype=torch.uint8)
    v[0, 40, 50] = v[1, 40, 50:55] = 1                                    # une note de 5 cases à la colonne 50
    q = quantize_to_reference(v, x, zone, 12)
    notes = [n for n in grid_to_notes(q) if zone[n[1]]]
    positions = {a % 12 for _, a, _ in grid_to_notes(np.asarray(x))}
    durees = {b - a for _, a, b in grid_to_notes(np.asarray(x))}
    assert len(notes) == 1 and notes[0][0] == 40 + 21                       # même hauteur
    assert notes[0][1] % 12 in positions and notes[0][2] - notes[0][1] in durees
    assert np.array_equal(q[:, :, ~zone], np.asarray(v)[:, :, ~zone])     # hors zone : inchangé


if __name__ == "__main__":
    test_calendrier()
    test_visible_inchange_et_attaque_tenue()
    test_meme_graine_meme_variante()
    test_tenue_orpheline_retiree()
    test_attaques_communes()
    test_bout_a_bout()
    test_colonne_une_par_une()
    test_variantes_une_par_une()
    test_ancrages_respectes()
    test_ancrages_tires_dans_l_original()
    test_cran_de_densite()
    test_mesures_cachees()
    test_densite_respectee()
    test_rythme_d_une_mesure()
    test_alignement_sur_l_original()
    print("test_sampling : OK")
