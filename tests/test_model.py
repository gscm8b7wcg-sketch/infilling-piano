import torch

from infilling.model import (InfillGRU, InfillTransformer, build_model, count_parameters,
                             load_model_config, prepare_input)


def fenetre_inventee(B=4, L=192):
    torch.manual_seed(0)
    x = (torch.rand(B, 2, 88, L) < 0.05).to(torch.uint8)
    masque = torch.zeros(B, L, dtype=torch.bool)
    masque[:, 48:96] = True
    valide = torch.zeros(B, L, dtype=torch.bool)
    valide[:, :144] = True
    metrique = torch.zeros(B, 2, L, dtype=torch.uint8)
    metrique[:, 0, 0:144:48] = 1                         # débuts de mesure
    metrique[:, 1, 0:144:12] = 1                         # débuts de temps
    return x, masque, metrique, valide


def test_formes_et_fuite():
    x, masque, metrique, valide = fenetre_inventee()
    entree = prepare_input(x, masque, metrique, valide)
    assert entree.shape == (4, 192, 180)
    assert entree[:, 48:96, :176].abs().sum() == 0       # cases cachées invisibles

    for model in (InfillGRU(largeur=32, n_couches=2).eval(),          # petits réseaux : test rapide
                  InfillTransformer(largeur=32, n_couches=2, n_tetes=4, ff=64).eval()):
        verifie_fuite(model, x, masque, metrique, valide)


def verifie_fuite(model, x, masque, metrique, valide):
    with torch.no_grad():
        ref = model(x, masque, metrique, valide)
        assert ref.shape == (4, 2, 88, 192)

        x_cache = x.clone()
        x_cache[:, :, :, 48:96] = 1 - x_cache[:, :, :, 48:96]     # on change les cases cachées
        assert torch.equal(model(x_cache, masque, metrique, valide), ref)

        x_visible = x.clone()
        x_visible[:, :, :, 0:48] = 1 - x_visible[:, :, :, 0:48]   # on change des cases visibles
        assert not torch.equal(model(x_visible, masque, metrique, valide), ref)


def test_transformer_ignore_le_remplissage():
    x, masque, metrique, valide = fenetre_inventee()
    model = InfillTransformer(largeur=32, n_couches=2, n_tetes=4, ff=64).eval()
    with torch.no_grad():
        ref = model(x, masque, metrique, valide)
        x2 = x.clone()
        x2[:, :, :, 144:] = 1                                   # on remplit les colonnes de remplissage
        assert torch.allclose(model(x2, masque, metrique, valide)[..., :144], ref[..., :144], atol=1e-6)


def test_configs():
    for nom, attendu in (("modele.json", "gru"), ("modele_transformer.json", "transformer")):
        cfg = load_model_config(nom)
        model = build_model(cfg)
        assert cfg["type"] == attendu
        print(f"{nom:24s} : {count_parameters(model):,} réglages")


def test_calque_d_ancrages():
    x, masque, metrique, valide = fenetre_inventee()
    anc = torch.zeros(4, 88, 192, dtype=torch.bool)
    anc[:, 40, 60] = True                                         # une note imposée dans la zone
    anc[:, 40, 10] = True                                         # hors zone : doit être ignorée
    e = prepare_input(x, masque, metrique, valide, anc)
    assert e.shape == (4, 192, 268)
    assert torch.all(e[:, 60, 180 + 40] == 1) and e[:, 10, 180 + 40].sum() == 0
    model = InfillTransformer(n_entree=268, largeur=32, n_couches=2, n_tetes=4, ff=64, ancrages=True).eval()
    with torch.no_grad():
        ref = model(x, masque, metrique, valide, anc)
        x_cache = x.clone()
        x_cache[:, :, :, 48:96] = 1 - x_cache[:, :, :, 48:96]
        assert torch.equal(model(x_cache, masque, metrique, valide, anc), ref)   # pas de fuite
        assert not torch.equal(model(x, masque, metrique, valide), ref)          # l'ancrage compte
    assert count_parameters(build_model(load_model_config("modele_transformer_ancrages.json"))) > 0


if __name__ == "__main__":
    test_formes_et_fuite()
    test_transformer_ignore_le_remplissage()
    test_configs()
    test_calque_d_ancrages()
    print("test_model : OK")